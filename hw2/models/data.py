import csv
import gzip
import json
import tarfile
from array import array
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


URL = "https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1"


def prepare_data():
    folder = Path("data/zen_dataset")
    files = ["user_ratings.gz", "item_meta.gz"]
    if not all((folder / name).is_file() for name in files):
        folder.mkdir(parents=True, exist_ok=True)
        archive = folder.parent / "zen_dataset.tar.gz"
        if not archive.exists():
            tmp = archive.with_suffix(".part")
            urlretrieve(URL, tmp)
            tmp.rename(archive)
        with tarfile.open(archive) as tar:
            for name in files:
                tar.extract("zen_dataset/" + name, path=folder.parent, filter="data")
    return folder


def read_ratings(folder, field):
    """Строки — пользователи, столбцы — статьи. Ноль в матрице означает пропуск."""
    users, items = [], {}
    columns, values = array("i"), array("b")
    offsets = [0]
    encode = {0: -1, 1: 1}
    csv.field_size_limit(10_000_000)
    with gzip.open(folder / "user_ratings.gz", "rt", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            ratings = json.loads(row[field].replace("'", '"'))
            users.append(int(row["userId"]))
            columns.extend(items.setdefault(key, len(items)) for key in ratings)
            values.extend(encode[y] for y in ratings.values())
            offsets.append(len(columns))

    matrix = csr_matrix((values, columns, offsets), shape=(len(users), len(items)))
    return matrix, pd.Index(users), pd.Index(map(int, items))


def split_train(train, seed):
    # Случайный порядок событий, затем границы 60% и 80% внутри каждой строки.
    rank = np.empty(train.nnz, dtype=np.int32)
    rank[np.random.RandomState(seed).permutation(train.nnz)] = np.arange(train.nnz, dtype=np.int32)
    part = np.empty(train.nnz, dtype=np.int8)
    for left, right in zip(train.indptr, train.indptr[1:]):
        order = np.argsort(rank[left:right]) + left
        a, b = int(0.6 * len(order)), int(0.8 * len(order))
        part[order[:a]] = 0
        part[order[a:b]] = 1
        part[order[b:]] = 2

    result = []
    for i in range(3):
        data = train.copy()
        data.data[part != i] = 0
        data.eliminate_zeros()
        result.append(data)
    return result


def read_items(folder, ids):
    chunks = pd.read_csv(folder / "item_meta.gz", usecols=["itemId", "title", "content"],
                         index_col="itemId", chunksize=3000)
    parts = []
    for chunk in chunks:
        rows = chunk[chunk.index.isin(ids)].dropna().copy()
        rows = rows[(rows.title.str.strip() != "") & (rows.content.str.strip() != "")]
        parts.append(rows.assign(content=rows.content.str[:2000]))
    return pd.concat(parts).sort_index()


def to_catalog(ratings, item_ids, catalog):
    """Выравниваем столбцы по каталогу, в том числе для неизвестных в тесте статей."""
    dst = catalog.get_indexer(item_ids)
    src = np.flatnonzero(dst >= 0)
    projection = csr_matrix((np.ones(len(src), dtype=np.int8), (src, dst[src])),
                            shape=(len(item_ids), len(catalog)))
    result = ratings @ projection
    result.sort_indices()
    return result
