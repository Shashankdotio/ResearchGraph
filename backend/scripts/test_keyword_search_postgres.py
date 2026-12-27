
from app.database import create_session_factory, create_database_engine
from app.config import settings
from app.services.keyword_search import search_keyword_chunks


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
                print(f"\n{'=' * 70}")
                print(f"QUERY: {query}")
                print("=" * 70)

                results = search_keyword_chunks(db, query, limit=5)

                if not results:
                    print("No matching passages found.")
                    continue

                for rank, result in enumerate(results, start=1):
                    print(
                        f"\nRank: {rank}"
                        f"\nPaper: {result.paper_title}"
                        f"\nPage: {result.page_number}"
                        f"\nChunk: {result.chunk_id}"
                        f"\nBM25 score: {result.bm25_score:.4f}"
                        f"\nText: {result.text[:350]}..."
                    )
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
