
import pymupdf

import app.api.documents as documents_api

from fastapi.testclient import TestClient
from sqlalchemy import select

from app.main import create_app
from app.models.document import PaperChunk
from app.services import pdf_storage


def create_test_client(tmp_path):
    database_url = f"sqlite:///{tmp_path / 'test.db'}"
    application = create_app(database_url, create_schema=True)
    return TestClient(application), application


def create_test_pdf():
    document = pymupdf.open()
    page = document.new_page()

    page.insert_textbox(
        (50, 50, 545, 790),
        "Transformers use attention mechanisms for sequence modeling. " * 40,
        fontsize=10,
    )

    pdf_bytes = document.tobytes()
    document.close()

    return pdf_bytes


def create_test_document(client):
    paper_response = client.post(
        "/papers",
        json={
            "source_id": "arxiv:vectorization-api-test",
            "title": "Vectorization API Test Paper",
        },
    )

    assert paper_response.status_code == 201
    paper_id = paper_response.json()["id"]

    # PDF ingestion now requires explicit source and rights approval.
    review_response = client.put(
        f"/papers/{paper_id}/source-review",
        json={
            "source_status": "verified",
            "publisher_url": "https://publisher.example/article",
            "verified_pdf_url": "https://publisher.example/article.pdf",
            "publication_version": "Version of Record",
            "source_evidence_notes": "Test fixture source review.",
            "rights_status": "approved",
            "license_name": "CC BY 4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "rights_evidence_notes": "Test fixture rights review.",
            "download_approved": True,
            "redistribution_approved": False,
            "reviewed_by": "Automated test",
        },
    )
    assert review_response.status_code == 200

    upload_response = client.post(
        f"/papers/{paper_id}/documents",
        files={
            "file": (
                "vectorization-test.pdf",
                create_test_pdf(),
                "application/pdf",
            )
        },
    )

    assert upload_response.status_code == 201

    return upload_response.json()


def configure_test_storage(monkeypatch, tmp_path):
    storage_dir = tmp_path / "storage" / "papers"

    monkeypatch.setattr(
        pdf_storage,
        "STORAGE_DIR",
        storage_dir,
    )
    monkeypatch.setattr(
        pdf_storage,
        "PROJECT_ROOT",
        tmp_path,
    )


def test_embed_document_endpoint_successfully(
    tmp_path, monkeypatch
):
    client, application = create_test_client(tmp_path)
    configure_test_storage(monkeypatch, tmp_path)

    try:
        document = create_test_document(client)

        def fake_embeddings(texts, batch_size=32):
            return [
                [0.1] * 384
                for _ in texts
            ]

        monkeypatch.setattr(
            documents_api,
            "embed_document_chunks",
            lambda db, document_id: fake_embeddings(
                [
                    chunk.text
                    for chunk in db.scalars(
                        select(PaperChunk).where(
                            PaperChunk.document_id == document_id,
                            PaperChunk.embedding.is_(None),
                        )
                    ).all()
                ]
            ) and save_test_embeddings(db, document_id)
        )

        response = client.post(
            f"/papers/{document['id']}/embed"
        )

        assert response.status_code == 200

        data = response.json()

        assert data["document_id"] == document["id"]
        assert data["chunks_embedded"] > 0

        with application.state.session_factory() as db:
            chunks = db.scalars(
                select(PaperChunk).where(
                    PaperChunk.document_id == document["id"]
                )
            ).all()

            assert all(chunk.embedding is not None for chunk in chunks)
            assert all(len(chunk.embedding) == 384 for chunk in chunks)

    finally:
        client.close()
        application.state.engine.dispose()


def save_test_embeddings(db, document_id):
    """Persist deterministic test vectors without loading the real model."""
    chunks = db.scalars(
        select(PaperChunk)
        .where(
            PaperChunk.document_id == document_id,
            PaperChunk.embedding.is_(None),
        )
        .order_by(PaperChunk.chunk_index)
    ).all()

    for chunk in chunks:
        chunk.embedding = [0.1] * 384

    db.commit()
    return len(chunks)


def test_embed_document_endpoint_returns_404_for_missing_document(
    tmp_path,
):
    client, application = create_test_client(tmp_path)

    try:
        response = client.post("/papers/999/embed")

        assert response.status_code == 404
        assert response.json()["detail"] == "Document not found."

    finally:
        client.close()
        application.state.engine.dispose()


def test_embed_document_endpoint_skips_existing_embeddings(
    tmp_path, monkeypatch
):
    client, application = create_test_client(tmp_path)
    configure_test_storage(monkeypatch, tmp_path)

    try:
        document = create_test_document(client)

        def fake_embed(db, document_id):
            return save_test_embeddings(db, document_id)

        monkeypatch.setattr(
            documents_api,
            "embed_document_chunks",
            fake_embed,
        )

        first_response = client.post(
            f"/papers/{document['id']}/embed"
        )

        second_response = client.post(
            f"/papers/{document['id']}/embed"
        )

        assert first_response.status_code == 200
        assert second_response.status_code == 200

        assert first_response.json()["chunks_embedded"] > 0
        assert second_response.json()["chunks_embedded"] == 0

    finally:
        client.close()
        application.state.engine.dispose()
