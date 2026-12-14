import numpy as np


def group_ndcg(examples, score, k=10):
    data = examples.sort_values([score, "dst"], ascending=[False, True])
    groups = data.groupby(["user", "src"])
    rank = groups.cumcount()
    data["gain"] = np.where(rank < k, data.y / np.log2(rank + 2), 0)
    dcg = groups["gain"].sum()
    positives = groups.y.sum()
    discounts = 1 / np.log2(np.arange(2, k + 2))
    ideal = np.r_[0, discounts.cumsum()][positives.clip(upper=k)]
    valid = positives > 0
    mixed = valid & (positives < groups.size())
    ndcg = dcg[valid] / ideal[valid]
    return {"Групп с 1": valid.sum(), "NDCG@10": ndcg.mean(),
            "Групп с 0 и 1": mixed.sum(), "NDCG@10 (0 и 1)": ndcg[mixed].mean()}


def evaluation_set(raw_counts, ratings, anchors, seen):
    """Фиксируем цели до пересечения со списками рекомендаций."""
    positive = (ratings > 0).astype(np.int8)
    targets = positive - positive.multiply(abs(seen))
    active = (anchors > 0).getnnz(axis=1) > 0
    has_targets = targets.getnnz(axis=1) > 0
    eligible = active & has_targets
    stats = {
        "Пользователей": len(raw_counts),
        "Без единиц": (raw_counts == 0).sum(),
        "Без новых целей в каталоге": ((raw_counts > 0) & ~has_targets).sum(),
        "С целями, но без опоры": (~active & has_targets).sum(),
        "Оцениваем пользователей": eligible.sum(),
        "Всего целей": raw_counts.sum(),
        "Вне каталога": raw_counts.sum() - positive.nnz,
        "Уже просмотрены": positive.nnz - targets.nnz,
        "Без опоры": targets[~active].nnz,
        "Оцениваем целей": targets[eligible].nnz,
    }
    return targets, eligible, stats


def evaluate(recs, targets, eligible):
    k = recs.shape[1]
    top = recs[eligible]
    count = targets.getnnz(axis=1)[eligible]
    users = np.repeat(np.flatnonzero(eligible), k)
    hits = targets[users, top.ravel()].A1.reshape(top.shape)
    hits[top < 0] = 0  # короткие списки дополнены до k значением -1
    discounts = 1 / np.log2(np.arange(2, k + 2))
    ideal = discounts.cumsum()[np.minimum(k, count) - 1]
    return {f"NDCG@{k}": np.mean((hits @ discounts) / ideal),
            f"Recall@{k}": np.mean(hits.sum(axis=1) / count)}
