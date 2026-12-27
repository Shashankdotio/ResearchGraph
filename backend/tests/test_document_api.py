
import pymupdf
import pytest

from fastapi.testclient import TestClient
from sqlalchemy import select, func

from app.main import create_app
from app.models.document import PaperDocument, PaperChunk
from app.services import pdf_storage


def create_test_client(tmp_path):
    database_url = f"sqlite:///{tmp_path / 'test.db'}"
    application = create_app(database_url, create_schema=True)
    return TestClient(application), application


def create_test_pdf():
    """Generate a valid PDF in memory."""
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


def create_test_paper(client):
    response = client.post(
        "/papers",
        json={
            "source_id": "arxiv:document-api-test",
            "title": "Document API Test Paper",
        },
    )

    assert response.status_code == 201
    paper_id = response.json()["id"]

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
    return paper_id


def configure_test_storage(monkeypatch, tmp_path):
    storage_dir = tmp_path / "storage" / "papers"

    monkeypatch.setattr(pdf_storage, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(pdf_storage, "PROJECT_ROOT", tmp_path)

    return storage_dir


def test_upload_pdf_successfully(tmp_path, monkeypatch):
    client, application = create_test_client(tmp_path)
    storage_dir = configure_test_storage(monkeypatch, tmp_path)

    try:
        paper_id = create_test_paper(client)

        response = client.post(
            f"/papers/{paper_id}/documents",
            files={
                "file": (
                    "transformer-paper.pdf",
                    create_test_pdf(),
                    "application/pdf",
                )
            },
        )

        assert response.status_code == 201

        data = response.json()

        assert data["paper_id"] == paper_id
        assert data["original_filename"] == "transformer-paper.pdf"
        assert data["page_count"] == 1
        assert data["chunk_count"] > 0
        assert data["file_size_bytes"] > 0
        assert len(data["sha256"]) == 64
        assert data["source_url"] is None
        assert data["downloaded_at"] is None

        with application.state.session_factory() as db:
            documents = db.scalars(select(PaperDocument)).all()
            chunks = db.scalars(select(PaperChunk)).all()

            assert len(documents) == 1
            assert len(chunks) == data["chunk_count"]

        assert len(list(storage_dir.glob("*.pdf"))) == 1

    finally:
        client.close()
        application.state.engine.dispose()


def test_upload_rejects_invalid_pdf(tmp_path, monkeypatch):
    client, application = create_test_client(tmp_path)
    storage_dir = configure_test_storage(monkeypatch, tmp_path)

    try:
        paper_id = create_test_paper(client)

        response = client.post(
            f"/papers/{paper_id}/documents",
            files={
                "file": (
                    "not-a-pdf.pdf",
                    b"This is not a PDF file.",
                    "application/pdf",
                )
            },
        )

        assert response.status_code == 415
        assert response.json()["detail"] == "The uploaded file is not a valid PDF."
        assert list(storage_dir.glob("*.pdf")) == []

    finally:
        client.close()
        application.state.engine.dispose()


def test_upload_rejects_duplicate_pdf(tmp_path, monkeypatch):
    client, application = create_test_client(tmp_path)
    storage_dir = configure_test_storage(monkeypatch, tmp_path)

    try:
        paper_id = create_test_paper(client)
        pdf_bytes = create_test_pdf()

        first_response = client.post(
            f"/papers/{paper_id}/documents",
            files={
                "file": ("first.pdf", pdf_bytes, "application/pdf")
            },
        )

        second_response = client.post(
            f"/papers/{paper_id}/documents",
            files={
                "file": ("renamed.pdf", pdf_bytes, "application/pdf")
            },
        )

        assert first_response.status_code == 201
        assert second_response.status_code == 409
        assert len(list(storage_dir.glob("*.pdf"))) == 1

    finally:
        client.close()
        application.state.engine.dispose()


def test_upload_rejects_missing_paper(tmp_path, monkeypatch):
    client, application = create_test_client(tmp_path)
    configure_test_storage(monkeypatch, tmp_path)

    try:
        response = client.post(
            "/papers/999/documents",
            files={
                "file": (
                    "paper.pdf",
                    create_test_pdf(),
                    "application/pdf",
                )
            },
        )

        assert response.status_code == 404
        assert response.json()["detail"] == "Paper not found."

    finally:
        client.close()
        application.state.engine.dispose()


def test_upload_rejects_files_over_20_mb(tmp_path, monkeypatch):
    client, application = create_test_client(tmp_path)
    storage_dir = configure_test_storage(monkeypatch, tmp_path)

    try:
        paper_id = create_test_paper(client)

        oversized_content = (
            b"%PDF-" + b"x" * (20 * 1024 * 1024)
        )

        response = client.post(
            f"/papers/{paper_id}/documents",
            files={
                "file": (
                    "large-paper.pdf",
                    oversized_content,
                    "application/pdf",
                )
            },
        )

        assert response.status_code == 413
        assert response.json()["detail"] == (
            "PDF exceeds the 20 MB upload limit."
        )
        assert list(storage_dir.glob("*.pdf")) == []

    finally:
        client.close()
        application.state.engine.dispose()



def test_upload_is_blocked_without_download_approval(tmp_path, monkeypatch):
    client, application = create_test_client(tmp_path)
    storage_dir = configure_test_storage(monkeypatch, tmp_path)

    try:
        paper_id = create_test_paper(client)
        pending_review = client.put(
            f"/papers/{paper_id}/source-review",
            json={
                "source_status": "pending",
                "rights_status": "pending",
                "download_approved": False,
                "redistribution_approved": False,
            },
        )
        assert pending_review.status_code == 200

        response = client.post(
            f"/papers/{paper_id}/documents",
            files={"file": ("paper.pdf", create_test_pdf(), "application/pdf")},
        )

        assert response.status_code == 403
        assert list(storage_dir.glob("*.pdf")) == []

    finally:
        client.close()
        application.state.engine.dispose()


def test_download_endpoint_stores_provenance_and_chunks(tmp_path, monkeypatch):
    client, application = create_test_client(tmp_path)
    storage_dir = configure_test_storage(monkeypatch, tmp_path)

    def fake_download(url, destination):
        destination.write_bytes(create_test_pdf())
        return destination.stat().st_size

    monkeypatch.setattr(
        "app.api.documents.download_verified_pdf",
        fake_download,
    )

    try:
        paper_id = create_test_paper(client)
        response = client.post(f"/papers/{paper_id}/documents/download")

        assert response.status_code == 201
        data = response.json()
        assert data["paper_id"] == paper_id
        assert data["source_url"] == "https://publisher.example/article.pdf"
        assert data["downloaded_at"] is not None
        assert data["page_count"] == 1
        assert data["chunk_count"] > 0
        assert len(list(storage_dir.glob("*.pdf"))) == 1

    finally:
        client.close()
        application.state.engine.dispose()


def test_download_endpoint_rejects_missing_verified_pdf_url(tmp_path, monkeypatch):
    client, application = create_test_client(tmp_path)
    configure_test_storage(monkeypatch, tmp_path)

    try:
        paper_id = create_test_paper(client)
        update = client.put(
            f"/papers/{paper_id}/source-review",
            json={
                "source_status": "verified",
                "publisher_url": "https://publisher.example/article",
                "verified_pdf_url": None,
                "rights_status": "approved",
                "license_name": "CC BY 4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "download_approved": True,
                "redistribution_approved": False,
                "reviewed_by": "Automated test",
            },
        )
        assert update.status_code == 200

        response = client.post(f"/papers/{paper_id}/documents/download")
        assert response.status_code == 409

    finally:
        client.close()
        application.state.engine.dispose()
