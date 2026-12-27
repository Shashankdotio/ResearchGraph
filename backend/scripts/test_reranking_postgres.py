
from app.config import settings
from app.database import create_database_engine, create_session_factory
from app.services.hybrid_search import search_hybrid_chunks
from app.services.reranking import rerank_results


def main():
    engine = create_database_engine(settings.database_url)
    SessionLocal = create_session_factory(engine)

    queries = [
        "multi head self attention",
        "positional encoding",
        "encoder decoder architecture",
        "parallelization recurrent neural networks",
    ]

    try:
        with SessionLocal() as db:
            for query in queries:
                print(f"\n{'=' * 80}")
                print(f"QUERY: {query}")
                print("=" * 80)

                candidates = search_hybrid_chunks(
                    db,
                    query,
                    limit=20,
                    candidate_limit=20,
                )

                print("\n--- BEFORE RERANKING (RRF) ---")

                for rank, result in enumerate(candidates[:5], start=1):
                    print(
                        f"\nRank: {rank}"
                        f"\nChunk: {result.chunk_id}"
                        f"\nPage: {result.page_number}"
                        f"\nRRF score: {result.rrf_score:.6f}"
                        f"\nText: {result.text[:250]}..."
                    )

                reranked = rerank_results(
                    query,
                    candidates,
                    limit=5,
                )

                print("\n--- AFTER RERANKING (CrossEncoder) ---")

                for rank, result in enumerate(reranked, start=1):
                    print(
                        f"\nRank: {rank}"
                        f"\nChunk: {result.chunk_id}"
                        f"\nPage: {result.page_number}"
                        f"\nCrossEncoder score: {result.reranker_score:.4f}"
                        f"\nOriginal semantic rank: {result.semantic_rank}"
                        f"\nOriginal keyword rank: {result.keyword_rank}"
                        f"\nText: {result.text[:350]}..."
                    )

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
