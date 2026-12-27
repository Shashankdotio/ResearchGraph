
from app.config import settings
from app.database import create_database_engine, create_session_factory
from app.services.hybrid_search import search_hybrid_chunks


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

                results = search_hybrid_chunks(
                    db,
                    query,
                    limit=5,
                    candidate_limit=20,
                )

                for rank, result in enumerate(results, start=1):
                    print(f"\nRank: {rank}")
                    print(f"Paper: {result.paper_title}")
                    print(f"Page: {result.page_number}")
                    print(f"Chunk: {result.chunk_id}")
                    print(f"RRF score: {result.rrf_score:.6f}")
                    print(f"Semantic rank: {result.semantic_rank}")
                    print(f"Keyword rank: {result.keyword_rank}")
                    print(f"Text: {result.text[:350]}...")

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
