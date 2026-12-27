
import json
from pathlib import Path
from statistics import mean

from app.config import settings
from app.database import create_database_engine, create_session_factory
from app.services.keyword_search import search_keyword_chunks
from app.services.semantic_search import search_similar_chunks
from app.services.hybrid_search import search_hybrid_chunks
from app.services.reranking import rerank_results
from app.services.retrieval_evaluation import (
    recall_at_k,
    reciprocal_rank,
    ndcg_at_k,
)


BACKEND_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = BACKEND_DIR / "evaluation" / "retrieval_dataset.json"
OUTPUT_PATH = BACKEND_DIR / "evaluation" / "retrieval_results.json"

TOP_K = 5
RANKING_K = 10
CANDIDATE_LIMIT = 100


def get_chunk_ids(results):
    return [result.chunk_id for result in results]


def evaluate_system(retrieved_ids, relevant_ids):
    return {
        "recall_at_5": recall_at_k(
            retrieved_ids, relevant_ids, TOP_K
        ),
        "mrr_at_10": reciprocal_rank(
            retrieved_ids, relevant_ids, RANKING_K
        ),
        "ndcg_at_10": ndcg_at_k(
            retrieved_ids, relevant_ids, RANKING_K
        ),
    }


def main():
    with open(DATASET_PATH, encoding="utf-8") as file:
        dataset = json.load(file)

    engine = create_database_engine(settings.database_url)
    SessionLocal = create_session_factory(engine)

    all_results = {}

    try:
        with SessionLocal() as db:
            for index, item in enumerate(dataset, start=1):
                query = item["query"]
                relevant_ids = item["relevant_chunk_ids"]

                print(f"\n{'=' * 80}")
                print(f"Query {index}: {query}")

                # 1. BM25 keyword retrieval
                keyword_results = search_keyword_chunks(
                    db=db,
                    query=query,
                    limit=RANKING_K,
                )

                # 2. BGE semantic retrieval
                semantic_results = search_similar_chunks(
                    db=db,
                    query=query,
                    limit=RANKING_K,
                )

                # 3. Hybrid retrieval using Reciprocal Rank Fusion
                hybrid_results = search_hybrid_chunks(
                    db=db,
                    query=query,
                    limit=CANDIDATE_LIMIT,
                    candidate_limit=CANDIDATE_LIMIT,
                )

                # 4. CrossEncoder reranking of hybrid candidates
                reranked_results = rerank_results(
                    query=query,
                    results=hybrid_results,
                    limit=RANKING_K,
                )

                retrieved_systems = {
                    "BM25": get_chunk_ids(keyword_results),
                    "BGE Semantic": get_chunk_ids(semantic_results),
                    "Hybrid RRF": get_chunk_ids(hybrid_results),
                    "Hybrid + CrossEncoder": get_chunk_ids(
                        reranked_results
                    ),
                }

                query_results = {
                    "relevant_chunk_ids": relevant_ids,
                    "systems": {},
                }

                for system_name, retrieved_ids in retrieved_systems.items():
                    metrics = evaluate_system(
                        retrieved_ids,
                        relevant_ids,
                    )

                    query_results["systems"][system_name] = {
                        "retrieved_chunk_ids": retrieved_ids,
                        "metrics": metrics,
                    }

                    print(f"\n{system_name}")
                    print(f"  Top results: {retrieved_ids[:TOP_K]}")
                    print(f"  Recall@5:    {metrics['recall_at_5']:.4f}")
                    print(f"  MRR@10:      {metrics['mrr_at_10']:.4f}")
                    print(f"  nDCG@10:     {metrics['ndcg_at_10']:.4f}")

                all_results[query] = query_results

        # Calculate average metrics across all queries
        summary = {}

        system_names = [
            "BM25",
            "BGE Semantic",
            "Hybrid RRF",
            "Hybrid + CrossEncoder",
        ]

        for system_name in system_names:
            query_metrics = [
                result["systems"][system_name]["metrics"]
                for result in all_results.values()
            ]

            summary[system_name] = {
                metric: mean(
                    result[metric] for result in query_metrics
                )
                for metric in [
                    "recall_at_5",
                    "mrr_at_10",
                    "ndcg_at_10",
                ]
            }

        report = {
            "dataset_queries": len(dataset),
            "top_k": TOP_K,
            "ranking_k": RANKING_K,
            "summary": summary,
            "per_query_results": all_results,
        }

        with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=2)

        print(f"\n{'=' * 80}")
        print("FINAL BENCHMARK SUMMARY")
        print(f"{'=' * 80}")

        print(
            f"{'System':<28}"
            f"{'Recall@5':>12}"
            f"{'MRR@10':>12}"
            f"{'nDCG@10':>12}"
        )

        for system_name, metrics in summary.items():
            print(
                f"{system_name:<28}"
                f"{metrics['recall_at_5']:>12.4f}"
                f"{metrics['mrr_at_10']:>12.4f}"
                f"{metrics['ndcg_at_10']:>12.4f}"
            )

        print(f"\nFull report saved to: {OUTPUT_PATH}")

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
