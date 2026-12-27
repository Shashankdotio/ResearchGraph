
from unittest.mock import patch
from uuid import uuid4

from sqlalchemy import select

from app.config import settings
from app.database import create_database_engine, create_session_factory
from app.models.database import PaperRecord
from app.models.document import PaperDocument, PaperChunk
from app.services.semantic_search import search_similar_chunks


def main():
    engine = create_database_engine(settings.database_url)
    SessionLocal = create_session_factory(engine)
    db = SessionLocal()

    paper = None
    document = None

    try:
        # Create an isolated test paper.
        unique_id = uuid4().hex

        paper = PaperRecord(
            source_id=f"test:semantic-search-{unique_id}",
            title="Semantic Search Integration Test",
            authors=["ResearchGraph Test"],
            publication_year=2026,
        )
        db.add(paper)
        db.flush()

        document = PaperDocument(
            paper_id=paper.id,
            original_filename="semantic-search-test.pdf",
            storage_path="test/semantic-search-test.pdf",
            sha256=unique_id,
            content_type="application/pdf",
            file_size_bytes=1024,
            page_count=2,
        )
        db.add(document)
        db.flush()

        # Two deliberately different vectors.
        matching_vector = [1.0] + [0.0] * 383
        unrelated_vector = [0.0, 1.0] + [0.0] * 382

        db.add_all([
            PaperChunk(
                document_id=document.id,
                chunk_index=0,
                page_number=1,
                text="Transformers use self-attention to model relationships between tokens.",
                char_start=0,
                char_end=70,
                embedding=matching_vector,
            ),
            PaperChunk(
                document_id=document.id,
                chunk_index=1,
                page_number=2,
                text="This passage discusses an unrelated research topic.",
                char_start=0,
                char_end=54,
                embedding=unrelated_vector,
            ),
        ])
        db.commit()

        # Use a known query vector so ranking is deterministic.
        with patch(
            "app.services.semantic_search.generate_query_embedding",
            return_value=matching_vector,
        ):
            results = search_similar_chunks(
                db=db,
                query="How do transformers use attention?",
                limit=2,
            )

        print("\nPostgreSQL semantic search results:")
        for result in results:
            print(f"\nPaper: {result.paper_title}")
            print(f"Page: {result.page_number}")
            print(f"Passage: {result.text}")
            print(f"Cosine distance: {result.cosine_distance:.6f}")

        assert len(results) == 2
        assert results[0].text.startswith("Transformers use self-attention")
        assert results[0].cosine_distance < results[1].cosine_distance
        assert results[0].page_number == 1

        print("\nSUCCESS: pgvector ranked the matching passage first.")

    finally:
        # Remove only records created by this test.
        if document is not None:
            db.execute(
                PaperChunk.__table__.delete().where(
                    PaperChunk.document_id == document.id
                )
            )
            db.execute(
                PaperDocument.__table__.delete().where(
                    PaperDocument.id == document.id
                )
            )

        if paper is not None:
            db.execute(
                PaperRecord.__table__.delete().where(
                    PaperRecord.id == paper.id
                )
            )

        db.commit()
        db.close()
        engine.dispose()


if __name__ == "__main__":
    main()
