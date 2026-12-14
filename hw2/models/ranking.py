import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .i2i import boost


BATCH = 256


def observed_pairs(pairs, history, ratings):
    """Тройки (пользователь, опора, кандидат) с известной оценкой кандидата."""
    readers = (history > 0).T.tocsr()
    dst = pairs.dst.to_numpy()
    rows = []
    for src, edges in pairs.groupby("src").indices.items():
        users = readers.indices[readers.indptr[src]:readers.indptr[src + 1]]
        known = ratings[users][:, dst[edges]].tocoo()
        rows.append(np.column_stack((users[known.row], edges[known.col], known.data > 0)))
    out = pd.DataFrame(np.vstack(rows).astype(np.int32), columns=["user", "edge", "y"])
    return out.join(pairs, on="edge")


def fit_attraction(pairs, examples, seed):
    features = ["rel", "graph", "common", "cosine", "title", "pop", "rate", "audience_rate"]
    model = boost(seed).fit(examples[features], examples.y)
    pairs["attr"] = model.predict_proba(pairs[features])[:, 1].astype(np.float32)


def weights(pairs, score, n_items):
    return csr_matrix((pairs[score].to_numpy(dtype=np.float32), (pairs.src, pairs.dst)),
                      shape=(n_items, n_items))


def top_k(scores, seen, k):
    """Убираем просмотренное. При равенстве оценок выбираем меньший ID."""
    result = np.full((seen.shape[0], k), -1, dtype=np.int32)
    available = np.ones(seen.shape[1], dtype=bool)
    for u in range(seen.shape[0]):
        viewed = seen.indices[seen.indptr[u]:seen.indptr[u + 1]]
        available[viewed] = False
        left, right = scores.indptr[u:u + 2]
        ids = scores.indices[left:right]
        keep = available[ids]
        ids, values = ids[keep], scores.data[left:right][keep]
        available[viewed] = True
        if len(ids) > k:
            best = values >= np.partition(values, -k)[-k]
            ids, values = ids[best], values[best]
        order = np.lexsort((ids, -values))[:k]
        result[u, :len(order)] = ids[order]
    return result


def recommend(anchors, seen, pairs, score, k):
    """Суммируем оценки по опорам, обрабатывая пользователей по частям."""
    matrix = weights(pairs, score, anchors.shape[1])
    result = []
    for start in range(0, anchors.shape[0], BATCH):
        batch = slice(start, start + BATCH)
        scores = (anchors[batch] > 0) @ matrix
        result.append(top_k(scores, seen[batch], k))
    return np.vstack(result)


def popular(history, seen, k):
    counts = (history > 0).getnnz(axis=0)
    order = np.argsort(-counts, kind="stable")[:seen.getnnz(axis=1).max() + k]
    available = np.ones(len(counts), dtype=bool)
    result = np.empty((seen.shape[0], k), dtype=np.int32)
    for u in range(seen.shape[0]):
        viewed = seen.indices[seen.indptr[u]:seen.indptr[u + 1]]
        available[viewed] = False
        result[u] = order[available[order]][:k]
        available[viewed] = True
    return result


def personal_features(anchors, seen, pairs, m):
    """Для топ-M по аттрактивности собираем признаки пары пользователь — статья."""
    matrices = {key: weights(pairs, key, anchors.shape[1]) for key in ("attr", "rel", "graph")}
    features = []
    for start in range(0, anchors.shape[0], BATCH):
        batch = slice(start, start + BATCH)
        likes = (anchors[batch] > 0).astype(np.float32)
        scores = likes @ matrices["attr"]
        pool = top_k(scores, seen[batch], m)
        u, r = np.nonzero(pool >= 0)
        if not len(u):
            continue
        c = pool[u, r]
        part = pd.DataFrame({"user": (u + start).astype(np.int32), "dst": c,
                             "attr": scores[u, c].A1})
        for name in ["rel", "graph"]:
            part[name] = (likes @ matrices[name])[u, c].A1
        part["likes"] = likes.getnnz(axis=1)[u]
        features.append(part)

    result = pd.concat(features, ignore_index=True)
    stats = pairs.drop_duplicates("dst").set_index("dst")
    result[["pop", "rate"]] = stats.loc[result.dst, ["pop", "rate"]].to_numpy()
    return result


def fit_ranker(pool, ratings, seed):
    y = ratings[pool.user.to_numpy(), pool.dst.to_numpy()].A1
    features = pool.drop(columns=["user", "dst"])
    known = y != 0
    labels = (y[known] == 1).astype(int)
    model = boost(seed).fit(features[known], labels)
    return model, np.bincount(labels)


def rerank(pool, model, seen, k):
    scores = model.predict_proba(pool[model.feature_names_in_])[:, 1]
    matrix = csr_matrix((scores, (pool.user, pool.dst)), shape=seen.shape)
    return top_k(matrix, seen, k)
