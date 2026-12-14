import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def make_pairs(history, k, beta, block=512):
    """Два перехода RP3β от опорной статьи через пользователя к кандидату."""
    likes = (history > 0).astype(np.float32)
    readers = likes.T.tocsr()
    degree = np.diff(readers.indptr).astype(np.float32)
    views = history.getnnz(axis=0).astype(np.float32)
    rate = (degree + 20 * degree.sum() / views.sum()) / (views + 20)
    to_user = normalize(readers, norm="l1")
    to_item = normalize(likes, norm="l1")
    penalty = degree ** (-beta)

    # В памяти держим переходы только для блока опор.
    neighbors, weights, shared, audience = [], [], [], []
    for start in range(0, len(degree), block):
        walk = to_user[start:start + block] @ to_item
        walk.data *= penalty[walk.indices]
        walk.sort_indices()
        for i in range(walk.shape[0]):
            src = start + i
            left, right = walk.indptr[i:i + 2]
            ids = walk.indices[left:right]
            score = walk.data[left:right]
            score[ids == src] = 0
            order = np.argsort(-score, kind="stable")[:k]
            order = order[score[order] > 0]
            dst = ids[order]
            neighbors.append(dst)
            weights.append(score[order])

            # Реакции на кандидатов среди тех, кому понравилась опора.
            users = readers.indices[readers.indptr[src]:readers.indptr[src + 1]]
            ratings = history[users][:, dst].toarray()
            common = (ratings > 0).sum(axis=0, dtype=np.int32)
            seen = np.count_nonzero(ratings, axis=0)
            shared.append(common)
            audience.append((common + 10 * rate[dst]) / (seen + 10))

    src = np.repeat(np.arange(len(degree), dtype=np.int32), list(map(len, neighbors)))
    dst = np.concatenate(neighbors)
    common = np.concatenate(shared).astype(np.float32)
    return pd.DataFrame({
        "src": src, "dst": dst, "graph": np.concatenate(weights), "common": common,
        "cosine": common / np.sqrt(degree[src] * degree[dst]),
        "audience_rate": np.concatenate(audience).astype(np.float32),
        "pop": degree[dst], "rate": rate[dst],
    })


def text_cosine(texts, pairs, **kwargs):
    """Косинусы только для выбранных пар статей."""
    vectorizer = TfidfVectorizer(min_df=3, sublinear_tf=True, dtype=np.float32, **kwargs)
    x = vectorizer.fit_transform(texts)
    scores = []
    for i in range(0, len(pairs), 10000):
        part = pairs.iloc[i:i + 10000]
        product = x[part.src.to_numpy()].multiply(x[part.dst.to_numpy()])
        scores.append(np.asarray(product.sum(axis=1)).ravel())
    return np.concatenate(scores)


def add_text_features(pairs, items, threshold):
    pairs["title"] = text_cosine(items.title, pairs, analyzer="char_wb", ngram_range=(3, 4))
    body = text_cosine(items.content, pairs, max_df=0.15,
                       token_pattern=r"(?u)\b[а-яёa-z]{4,}\b")
    pairs["related"] = body >= threshold


def boost(seed):
    return HistGradientBoostingClassifier(
        max_iter=60, max_leaf_nodes=15, min_samples_leaf=100,
        learning_rate=0.1, early_stopping=False, random_state=seed,
    )


def fit_relevance(pairs, n_items, seed):
    held_out = np.random.default_rng(seed).random(n_items) < 0.2
    train = ~held_out[pairs.src] & ~held_out[pairs.dst]
    features = ["title", "graph", "cosine", "common"]
    model = boost(seed).fit(pairs.loc[train, features], pairs.loc[train, "related"])
    pairs["rel"] = model.predict_proba(pairs[features])[:, 1].astype(np.float32)
    return held_out


def filter_pairs(pairs, limit):
    # При равенстве оценок сохраняем исходный порядок RP3β.
    rank = pairs.groupby("src").rel.rank(ascending=False, method="first")
    return pairs[rank <= limit].reset_index(drop=True)
