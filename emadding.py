# """
# Title + summary se embeddings banata hai (sentence-transformers).

# Pehle ek baar:  pip install sentence-transformers
# Run:            python make_embeddings.py

# Output (D:/Limeox project 1/):
#   embeddings_<model>_<mode>.npy   -> float32 array, shape (rows, dim), normalized
#   embedding_ids.csv               -> har embedding ki row ka source_row_index (isi order mein)
# Beech mein ruk jaye to dobara chalao, jo hissay ban chuke hain wo skip ho jate hain.
# """
# import os, time
# import numpy as np
# import pandas as pd
# from sentence_transformers import SentenceTransformer

# FOLDER = "D:/Limeox project 1/"
# INPUT = FOLDER + "summary/news_final_with_summary.csv"

# MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # tez aur halka (384 dim). Behtar lekin slow: "BAAI/bge-base-en-v1.5"
# MODE = "combined"      # "combined": title + summary ek saath  |  "separate": title aur summary ke alag alag embeddings
# TEST_ROWS = 0          # 500 likho to sirf pehli 500 rows ka test. 0 = poora data
# CHUNK = 5000           # itni rows ke baad save
# BATCH = 64

# name = MODEL.split("/")[-1]
# tag = "_test" if TEST_ROWS else ""

# df = pd.read_csv(INPUT, usecols=["source_row_index", "title_clean", "summary"]).fillna("")
# if TEST_ROWS:
#     df = df.head(TEST_ROWS)
# df["title_clean"] = df["title_clean"].astype(str).str.strip()
# df["summary"] = df["summary"].astype(str).str.strip()
# print("Rows:", len(df), "| Model:", name, "| Mode:", MODE)

# model = SentenceTransformer(MODEL)
# model.max_seq_length = 256

# if MODE == "combined":
#     texts = {"": (df["title_clean"] + ". " + df["summary"]).tolist()}
# elif MODE == "separate":
#     texts = {"title_": df["title_clean"].tolist(), "summary_": df["summary"].tolist()}
# else:
#     raise SystemExit("MODE 'combined' ya 'separate' hona chahiye")

# parts_dir = FOLDER + f"embedding_parts{tag}_{name}_{MODE}/"
# os.makedirs(parts_dir, exist_ok=True)

# t0 = time.time()
# n_chunks = (len(df) + CHUNK - 1) // CHUNK
# for k in range(n_chunks):
#     lo, hi = k * CHUNK, min(len(df), (k + 1) * CHUNK)
#     for prefix, tx in texts.items():
#         pf = parts_dir + f"{prefix}part_{k:04d}.npy"
#         if os.path.exists(pf):
#             continue
#         emb = model.encode(tx[lo:hi], batch_size=BATCH, normalize_embeddings=True,
#                            show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
#         np.save(pf, emb)
#     done = hi
#     el = time.time() - t0
#     print(f"{done}/{len(df)} | {el/60:.1f} min guzray", flush=True)

# final = {}
# for prefix in texts:
#     arr = np.concatenate([np.load(parts_dir + f"{prefix}part_{k:04d}.npy") for k in range(n_chunks)])
#     assert len(arr) == len(df), "rows ka number mel nahi khaya"
#     out = FOLDER + f"{prefix}embeddings{tag}_{name}_{MODE}.npy" if prefix else FOLDER + f"embeddings{tag}_{name}_{MODE}.npy"
#     np.save(out, arr)
#     final[prefix] = arr
#     print("Save ho gayi:", out, "| shape:", arr.shape)

# df[["source_row_index"]].to_csv(FOLDER + f"embedding_ids{tag}.csv", index=False)

# # ---- chhota sanity check: pehli article se milti julti 3 articles ----
# ref = final.get("summary_", final.get(""))
# sims = ref @ ref[0]
# top = np.argsort(-sims)[1:4]
# print("\nSANITY CHECK")
# print("Article:", df.loc[0, "title_clean"])
# for i in top:
#     print(f"  {sims[i]:.2f} | {df.loc[i, 'title_clean']}")
import numpy as np, pandas as pd
emb = np.load("D:/Limeox project 1/embeddings_all-MiniLM-L6-v2_combined.npy")
ids = pd.read_csv("D:/Limeox project 1/embedding_ids.csv")["source_row_index"]
df = pd.read_csv("D:/Limeox project 1/summary/news_final_with_summary.csv", usecols=["source_row_index"])
print(emb.shape, (ids.values == df["source_row_index"].values).all())   # (66706, 384) True