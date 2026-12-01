import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.decomposition import IncrementalPCA

base = r"D:\mmctr\WWW2025_MMCTR_Challenge\data"
raw_path = base + r"\MicroLens_1M_x2_full\item_raw_feature.parquet"
info_path = base + r"\item_info_original.parquet"
out_path = base + r"\MicroLens_1M_x2\item_info.parquet"

pf = pq.ParquetFile(raw_path)
cols = ["item_id", "txt_emb_BERT", "img_emb_CLIPRN50"]

def lire(col):
    for b in pf.iter_batches(batch_size=4000, columns=[col]):
        yield np.stack(b.column(col).to_pylist()).astype("float32")

# PCA texte (BERT 768D -> 64D)
pca_t = IncrementalPCA(n_components=64)
for X in lire("txt_emb_BERT"):
    pca_t.partial_fit(X)

# PCA image (CLIP 1024D -> 64D)
pca_i = IncrementalPCA(n_components=64)
for X in lire("img_emb_CLIPRN50"):
    pca_i.partial_fit(X)

# Transformer, puis concatener (64 + 64 = 128)
ids, T, I = [], [], []
for b in pf.iter_batches(batch_size=4000, columns=cols):
    ids.append(np.array(b.column("item_id").to_pylist()))
    T.append(pca_t.transform(np.stack(b.column("txt_emb_BERT").to_pylist()).astype("float32")))
    I.append(pca_i.transform(np.stack(b.column("img_emb_CLIPRN50").to_pylist()).astype("float32")))
ids = np.concatenate(ids)
T = np.vstack(T); I = np.vstack(I)
T = T / T.std(); I = I / I.std()
emb = np.hstack([T, I]).astype("float32")
print("embeddings :", emb.shape)

# Ecrire dans item_info (la ligne 0 reste a zero)
info = pd.read_parquet(info_path)
table = np.zeros((int(info["item_id"].max()) + 1, 128), dtype="float32")
table[ids] = emb
info["item_emb_d128"] = list(table[info["item_id"].values])
info.to_parquet(out_path)
print("ligne 0 (doit etre 0) :", float(np.abs(info["item_emb_d128"].iloc[0]).sum()))
print("ecrit :", out_path)