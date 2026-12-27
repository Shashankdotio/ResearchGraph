import tempfile
from datetime import datetime, timezone
from pathlib import Path

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    UploadFile,
    status,
)
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.dependencies import get_db
from app.models.database import PaperRecord
from app.models.document import PaperChunk, PaperDocument
from app.models.document_schemas import (
    DocumentUploadResponse,
    EmbeddingResponse,
)
from app.models.source_verification import PaperSourceReview
from app.services.pdf_downloader import PDFDownloadError, download_verified_pdf
from app.services.pdf_storage import DuplicateDocumentError, store_pdf
from app.services.vectorization import embed_document_chunks

router = APIRouter(prefix="/papers", tags=["documents"])

MAX_UPLOAD_SIZE = 20 * 1024 * 1024  # 20 MB
UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MB


def _require_download_approval(db: Session, paper_id: int) -> PaperSourceReview:
    """Require a reviewed source and explicit download permission."""
    if db.get(PaperRecord, paper_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Paper not found.",
        )

    review = db.scalar(
        select(PaperSourceReview).where(PaperSourceReview.paper_id == paper_id)
    )

    if (
        review is None
        or review.source_status != "verified"
        or review.rights_status != "approved"
        or not review.download_approved
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="PDF ingestion is blocked until source verification, rights approval, and download approval are complete.",
        )

    return review


def _document_response(db: Session, document: PaperDocument) -> DocumentUploadResponse:
    chunk_count = db.scalar(
        select(func.count())
        .select_from(PaperChunk)
        .where(PaperChunk.document_id == document.id)
    ) or 0

    return DocumentUploadResponse(
        id=document.id,
        paper_id=document.paper_id,
        original_filename=document.original_filename,
        sha256=document.sha256,
        file_size_bytes=document.file_size_bytes,
        page_count=document.page_count,
        chunk_count=chunk_count,
        created_at=document.created_at,
        source_url=document.source_url,
        downloaded_at=document.downloaded_at,
    )


@router.post(
    "/{paper_id}/documents",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
def upload_paper_document(
    paper_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> DocumentUploadResponse:
    """Upload a PDF only after its source and download rights are approved."""
    _require_download_approval(db, paper_id)
    temp_path = None

    try:
        total_size = 0
        with tempfile.NamedTemporaryFile(
            suffix=".pdf",
            prefix="researchgraph-upload-",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)

            while True:
                content = file.file.read(UPLOAD_CHUNK_SIZE)
                if not content:
                    break
                total_size += len(content)
                if total_size > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail="PDF exceeds the 20 MB upload limit.",
                    )
                temp_file.write(content)

        with temp_path.open("rb") as uploaded_file:
            signature = uploaded_file.read(5)

        if signature != b"%PDF-":
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="The uploaded file is not a valid PDF.",
            )

        document = store_pdf(
            db=db,
            paper_id=paper_id,
            file_path=temp_path,
            original_filename=file.filename or "uploaded.pdf",
        )
        return _document_response(db, document)

    except DuplicateDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        if "does not exist" in str(exc):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Paper not found.",
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        file.file.close()


@router.post(
    "/{paper_id}/documents/download",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
def download_paper_document(
    paper_id: int,
    db: Session = Depends(get_db),
) -> DocumentUploadResponse:
    """Download the manually verified PDF URL after explicit rights approval."""
    review = _require_download_approval(db, paper_id)

    if not review.verified_pdf_url:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="No verified PDF URL is recorded for this paper.",
        )

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=".pdf",
            prefix="researchgraph-download-",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)

        download_verified_pdf(review.verified_pdf_url, temp_path)
        downloaded_at = datetime.now(timezone.utc)
        document = store_pdf(
            db=db,
            paper_id=paper_id,
            file_path=temp_path,
            original_filename=f"paper-{paper_id}.pdf",
            source_url=review.verified_pdf_url,
            downloaded_at=downloaded_at,
        )
        return _document_response(db, document)

    except PDFDownloadError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except DuplicateDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


@router.post(
    "/{document_id}/embed",
    response_model=EmbeddingResponse,
)
def embed_document(
    document_id: int,
    db: Session = Depends(get_db),
):
    """Generate and store embeddings for a document's chunks."""
    document = db.get(PaperDocument, document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    try:
        embedded_count = embed_document_chunks(db=db, document_id=document_id)
        return EmbeddingResponse(
            document_id=document_id,
            chunks_embedded=embedded_count,
            message="Document embeddings processed successfully.",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate document embeddings.",
        ) from exc
