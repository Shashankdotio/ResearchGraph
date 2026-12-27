
import json

from sqlalchemy import select

from app.database import create_database_engine, create_session_factory
from app.config import settings
from app.models.document import PaperChunk

engine = create_database_engine(settings.database_url)
SessionLocal = create_session_factory(engine)

with open("evaluation/retrieval_dataset.json", encoding="utf-8") as file:
    dataset = json.load(file)

chunk_ids = sorted({
    chunk_id
    for item in dataset
    for chunk_id in item["relevant_chunk_ids"]
})

with SessionLocal() as db:
    chunks = db.scalars(
        select(PaperChunk).where(PaperChunk.id.in_(chunk_ids))
    ).all()

    found = {chunk.id: chunk for chunk in chunks}

    for query_item in dataset:
        print("\n" + "=" * 90)
        print("QUERY:", query_item["query"])

        for chunk_id in query_item["relevant_chunk_ids"]:
            chunk = found.get(chunk_id)

            print(f"\nChunk ID: {chunk_id}")

            if chunk is None:
                print("NOT FOUND IN DATABASE")
                continue

            print(f"Page: {chunk.page_number}")
            print(f"Text: {chunk.text[:700]}")

engine.dispose()
