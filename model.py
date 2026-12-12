import sys, json, hashlib, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (accuracy_score, f1_score, classification_report, confusion_matrix)

# ======================= SETTINGS (sirf yahan badlein) =======================
DATA_FILE  = r"D:\Limeox project 1\final_categorized.csv"
OUT_DIR    = Path(r"D:\Limeox project 1\model_output")
LABEL_COL  = "category"
TEXT_COLS  = ["title_clean", "summary"]          # embedding ka input
EMB_MODEL  = "sentence-transformers/all-MiniLM-L6-v2"
EMB_MAXLEN = 128

# --- Ratta rokne wali settings ---
HIDDEN         = (256, 128)   # chhota network = kam ratta
DROPOUT        = 0.4          # hidden layers par
INPUT_DROPOUT  = 0.1          # embedding ke kuch numbers random band
INPUT_NOISE    = 0.15         # embedding mein halka random shor
MIXUP_ALPHA    = 0.2          # do rows ko mila kar seekhna (0 = band)
LABEL_SMOOTH   = 0.1
WEIGHT_DECAY   = 5e-2         # regularization (L2)
USE_CLASS_WEIGHTS = True
DROP_NOISY_TRAIN  = 0.10      # train se har category ki sab se door 10% rows hatao (0 = band)
NOISE_COL         = "dist_to_center"   # CSV mein ho to use hoga, warna chhor diya jayega
N_SEEDS        = 3            # 3 alag models ka ensemble (variance kam)

# --- Training ---
EPOCHS, BATCH_SIZE, LR = 100, 256, 1e-3
PATIENCE = 10                 # early stopping (val macro F1 par)
MAX_GRAD_NORM = 1.0
SEED = 42
# ==============================================================================

OUT_DIR.mkdir(parents=True, exist_ok=True)

class Tee:
    def __init__(self, *s): self.s = s
    def write(self, d):
        for x in self.s: x.write(d); x.flush()
    def flush(self):
        for x in self.s: x.flush()
_log = open(OUT_DIR / "training_result.txt", "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, _log)

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed_all(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# ---------------- 1. Data ----------------
df = pd.read_csv(DATA_FILE, low_memory=False)
for c in TEXT_COLS + [LABEL_COL]:
    if c not in df.columns:
        raise SystemExit(f"Column nahi mila: {c}\nAvailable: {df.columns.tolist()}")
df = df.dropna(subset=[LABEL_COL]).copy()
df["text"] = (df[TEXT_COLS].fillna("").astype(str)
              .apply(lambda r: " . ".join(r.values), axis=1).str.split().str.join(" "))
df = df[df["text"].str.len() > 20]
df = df.drop_duplicates("text").reset_index(drop=True)      # duplicate = leakage
print("Rows:", len(df))

classes = sorted(df[LABEL_COL].unique())
y = df[LABEL_COL].map({c: i for i, c in enumerate(classes)}).values

# ---------------- 2. Split 80/10/10 (pehle split, phir kuch bhi) ----------------
idx = np.arange(len(df))
tr_i, tmp_i = train_test_split(idx, test_size=0.20, stratify=y, random_state=SEED)
va_i, te_i  = train_test_split(tmp_i, test_size=0.50, stratify=y[tmp_i], random_state=SEED)
print(f"Train {len(tr_i)} | Val {len(va_i)} | Test {len(te_i)}")

# ---------------- 3. Embeddings (ek baar, cache) ----------------
cache = OUT_DIR / "embeddings_aligned.npy"
keyf = cache.with_suffix(".key")
key = hashlib.md5((EMB_MODEL + str(EMB_MAXLEN) + "\n".join(df["text"])).encode("utf-8")).hexdigest()
if cache.exists() and keyf.exists() and keyf.read_text() == key:
    emb = np.load(cache); print("Cached embeddings:", emb.shape)
else:
    from sentence_transformers import SentenceTransformer
    print("Embeddings ban rahi hain (sirf ek baar, CPU par kafi waqt lag sakta hai)...")
    t0 = time.time()
    m = SentenceTransformer(EMB_MODEL, device=device)
    m.max_seq_length = EMB_MAXLEN
    emb = m.encode(df["text"].tolist(), batch_size=64, show_progress_bar=True,
                   normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    np.save(cache, emb); keyf.write_text(key)
    print(f"Done in {(time.time()-t0)/60:.1f} min:", emb.shape)
assert len(emb) == len(df), "Embeddings aur CSV rows barabar nahi"

# ---------------- 4. Sirf TRAIN se noisy rows hatana (val/test ko haath nahi lagta) ----------------
fit_i = tr_i
if DROP_NOISY_TRAIN > 0 and NOISE_COL in df.columns:
    dist = pd.to_numeric(df[NOISE_COL], errors="coerce")
    keep = []
    for k in range(len(classes)):
        ids = tr_i[y[tr_i] == k]
        d = dist.iloc[ids]
        thr = d.quantile(1 - DROP_NOISY_TRAIN)
        keep += list(ids[(d <= thr) | d.isna()])
    fit_i = np.array(sorted(keep))
    print(f"Noisy train rows hata di: {len(tr_i) - len(fit_i)} (train ab {len(fit_i)}). Val/Test waisa hi.")
elif DROP_NOISY_TRAIN > 0:
    print(f"NOTE: '{NOISE_COL}' column nahi mila, noisy rows nahi hatayi gayin.")

# ---------------- 5. Normalization + class weights (sirf train se) ----------------
sc = StandardScaler().fit(emb[fit_i])
X = sc.transform(emb).astype(np.float32)
cw = compute_class_weight("balanced", classes=np.arange(len(classes)), y=y[fit_i])
print("\nClass weights (train rows se):")
for i, w in enumerate(cw):
    print(f"  {classes[i]:14s} rows={int((y[fit_i]==i).sum()):>5}  weight={w:.3f}")
wt = torch.tensor(cw, dtype=torch.float32, device=device) if USE_CLASS_WEIGHTS else None

def loader(ids, shuffle):
    ds = TensorDataset(torch.from_numpy(X[ids]), torch.from_numpy(y[ids]).long())
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)

tr_ld, tr_eval, va_ld, te_ld = loader(fit_i, True), loader(fit_i, False), loader(va_i, False), loader(te_i, False)

# ---------------- 6. Model ----------------
def build():
    layers, d = [nn.Dropout(INPUT_DROPOUT)], X.shape[1]
    for h in HIDDEN:
        layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(DROPOUT)]; d = h
    layers.append(nn.Linear(d, len(classes)))
    return nn.Sequential(*layers).to(device)

train_crit = nn.CrossEntropyLoss(weight=wt, label_smoothing=LABEL_SMOOTH)
eval_crit  = nn.CrossEntropyLoss()           # plain loss, taake train/val loss barabar compare hon

@torch.no_grad()
def predict_proba(model, ld):
    model.eval(); P, L = [], []
    for xb, yb in ld:
        P.append(torch.softmax(model(xb.to(device)), -1).cpu()); L.append(yb)
    return torch.cat(P).numpy(), torch.cat(L).numpy()

def nll(P, Y):
    return float(-np.log(np.clip(P[np.arange(len(Y)), Y], 1e-9, 1)).mean())

def train_one(seed):
    seed_all(seed)
    model = build()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    best_f1, bad, best_state, hist = -1.0, 0, None, []
    for ep in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in tr_ld:
            xb, yb = xb.to(device), yb.to(device)
            xb = xb + INPUT_NOISE * torch.randn_like(xb)                  # shor
            opt.zero_grad()
            if MIXUP_ALPHA > 0:                                           # mixup
                lam = float(np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA))
                perm = torch.randperm(len(xb), device=device)
                out = model(lam * xb + (1 - lam) * xb[perm])
                loss = lam * train_crit(out, yb) + (1 - lam) * train_crit(out, yb[perm])
            else:
                loss = train_crit(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            opt.step()
        Ptr, Ytr = predict_proba(model, tr_eval); Pva, Yva = predict_proba(model, va_ld)
        tl, vl = nll(Ptr, Ytr), nll(Pva, Yva)
        ta, va = accuracy_score(Ytr, Ptr.argmax(1)), accuracy_score(Yva, Pva.argmax(1))
        vf = f1_score(Yva, Pva.argmax(1), average="macro"); sched.step(vf)
        hist.append(dict(seed=seed, epoch=ep, train_loss=tl, train_acc=ta, val_loss=vl,
                         val_acc=va, val_f1=vf, loss_ratio=vl / tl))
        print(f"[seed {seed}] epoch {ep:>3} | train loss {tl:.4f} acc {ta:.4f} | "
              f"val loss {vl:.4f} acc {va:.4f} F1 {vf:.4f} | ratio {vl/tl:.2f}")
        if vf > best_f1:
            best_f1, bad = vf, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"[seed {seed}] early stopping, best val F1 {best_f1:.4f}"); break
    model.load_state_dict(best_state)
    return model, hist, best_f1

# ---------------- 7. Ensemble train ----------------
models, all_hist = [], []
for s in range(N_SEEDS):
    print(f"\n===== Model {s+1}/{N_SEEDS} =====")
    m, h, f = train_one(SEED + s)
    models.append(m); all_hist += h

def ens_proba(ld):
    Ps = [predict_proba(m, ld) for m in models]
    return np.mean([p for p, _ in Ps], axis=0), Ps[0][1]

Ptr, Ytr = ens_proba(tr_eval); Pva, Yva = ens_proba(va_ld); Pte, Yte = ens_proba(te_ld)
tr_acc, va_acc, te_acc = (accuracy_score(Ytr, Ptr.argmax(1)), accuracy_score(Yva, Pva.argmax(1)),
                          accuracy_score(Yte, Pte.argmax(1)))
tr_l, va_l, te_l = nll(Ptr, Ytr), nll(Pva, Yva), nll(Pte, Yte)

print("\n================ FINAL RESULT (ensemble) ================")
for n, a, ls, P, Yy in (("Train", tr_acc, tr_l, Ptr, Ytr), ("Val  ", va_acc, va_l, Pva, Yva),
                        ("Test ", te_acc, te_l, Pte, Yte)):
    print(f"{n} accuracy {a:.4f} | macro F1 {f1_score(Yy, P.argmax(1), average='macro'):.4f} | loss {ls:.4f}")
gap = tr_acc - te_acc
print(f"Train-Test accuracy gap: {gap:.4f}")
print(f"Loss ratio (test/train): {te_l / tr_l:.2f}")
verdict = ("Bohat acha: model seekh raha hai, ratta nahi." if gap < 0.03 and te_l / tr_l < 1.3 else
           "Theek hai: thora overfitting, lekin qabil-e-qubool." if gap < 0.08 else
           "Overfitting ab bhi hai: DROPOUT/WEIGHT_DECAY/INPUT_NOISE barhayein ya HIDDEN chhota karein.")
print("Natija:", verdict)

pred = Pte.argmax(1)
print("\nCategory wise result (test set):\n")
print(classification_report(Yte, pred, target_names=classes, digits=4))
cm = pd.DataFrame(confusion_matrix(Yte, pred), index=classes, columns=classes)
print(cm.to_string())

# ---------------- 8. Save ----------------
pd.DataFrame(all_hist).to_csv(OUT_DIR / "training_history.csv", index=False)
cm.to_csv(OUT_DIR / "confusion_matrix.csv")
(OUT_DIR / "label_map.json").write_text(json.dumps({c: i for i, c in enumerate(classes)}, indent=2), encoding="utf-8")
torch.save({"states": [m.state_dict() for m in models], "hidden": HIDDEN, "classes": classes,
            "scaler_mean": sc.mean_, "scaler_scale": sc.scale_, "emb_model": EMB_MODEL,
            "emb_maxlen": EMB_MAXLEN, "text_cols": TEXT_COLS}, OUT_DIR / "model_bundle.pt")
res = df.loc[te_i, ["title_clean", LABEL_COL]].copy()
res["predicted"] = [classes[i] for i in pred]
res["confidence"] = Pte.max(1).round(4)
res.to_csv(OUT_DIR / "test_predictions.csv", index=False, encoding="utf-8-sig")
res[res[LABEL_COL] != res["predicted"]].sort_values("confidence", ascending=False)\
   .to_csv(OUT_DIR / "wrong_predictions.csv", index=False, encoding="utf-8-sig")
print("\nSaved in:", OUT_DIR)
sys.stdout = sys.__stdout__
_log.close()