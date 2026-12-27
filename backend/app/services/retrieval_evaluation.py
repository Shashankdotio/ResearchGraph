
import math


def recall_at_k(
    retrieved_ids: list[int],
    relevant_ids: list[int],
    k: int = 5,
) -> float:
    """Calculate the fraction of relevant chunks found in the top k."""
    if not relevant_ids:
        return 0.0

    retrieved = set(retrieved_ids[:k])
    relevant = set(relevant_ids)

    return len(retrieved & relevant) / len(relevant)


def reciprocal_rank(
    retrieved_ids: list[int],
    relevant_ids: list[int],
    k: int = 10,
) -> float:
    """Calculate the reciprocal rank of the first relevant result."""
    relevant = set(relevant_ids)

    for rank, chunk_id in enumerate(retrieved_ids[:k], start=1):
        if chunk_id in relevant:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(
    retrieved_ids: list[int],
    relevant_ids: list[int],
    k: int = 10,
) -> float:
    """Calculate normalized discounted cumulative gain with binary relevance."""
    relevant = set(relevant_ids)

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(retrieved_ids[:k], start=1)
        if chunk_id in relevant
    )

    ideal_relevant_count = min(len(relevant), k)

    if ideal_relevant_count == 0:
        return 0.0

    ideal_dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    return dcg / ideal_dcg
