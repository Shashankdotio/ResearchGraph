
import tempfile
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
from app.models.document import PaperChunk
from app.models.document_schemas import DocumentUploadResponse
from app.services.pdf_storage import (
    DuplicateDocumentError,
    store_pdf,
)

router = APIRouter(prefix="/papers", tags=["documents"])

MAX_UPLOAD_SIZE = 20 * 1024 * 1024  # 20 MB
UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MB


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
    """Upload a PDF, extract its text, and store its chunks."""

    temp_path = None

    try:
        # Write the upload to a temporary file in bounded chunks.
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
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail="PDF exceeds the 20 MB upload limit.",
                    )

                temp_file.write(content)

        # Validate the actual PDF signature.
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
        )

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
