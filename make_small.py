import pyarrow as pa
import pyarrow.parquet as pq

src = r"D:\mmctr\WWW2025_MMCTR_Challenge\data\MicroLens_1M_x2_full"
dst = r"D:\mmctr\WWW2025_MMCTR_Challenge\data\MicroLens_1M_x2"

# (nombre de lignes voulues, on prend 1 paquet sur "saut")
reglages = {"train": (80000, 10), "valid": (20000, 3), "test_unlabeled": (10000, 3)}
for nom, (n, saut) in reglages.items():
    pf = pq.ParquetFile(src + "\\" + nom + ".parquet")
    morceaux, total = [], 0
    for i, batch in enumerate(pf.iter_batches(batch_size=2000)):
        if i % saut != 0:
            continue
        if total + batch.num_rows > n:
            batch = batch.slice(0, n - total)
        morceaux.append(batch)
        total += batch.num_rows
        if total >= n:
            break
    table = pa.Table.from_batches(morceaux)
    pq.write_table(table, dst + "\\" + nom + ".parquet")
    print(nom, ":", table.num_rows, "lignes")