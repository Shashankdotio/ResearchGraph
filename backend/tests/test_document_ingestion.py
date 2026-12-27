
import pymupdf

from app.services.document_ingestion import process_pdf



def create_test_pdf(path):
    document = pymupdf.open()

    page1 = document.new_page()
    page1.insert_textbox(
        (50, 50, 545, 790),
        "Transformers are useful for sequence modeling. " * 40,
        fontsize=10,
    )

    page2 = document.new_page()
    page2.insert_textbox(
        (50, 50, 545, 790),
        "Attention mechanisms improve contextual learning. " * 40,
        fontsize=10,
    )

    document.save(path)
    document.close()


def test_process_pdf_extracts_and_chunks_document(tmp_path):
    pdf_path = tmp_path / "research_paper.pdf"
    create_test_pdf(pdf_path)

    result = process_pdf(pdf_path, max_chars=300, overlap=50)

    assert result.document.filename == "research_paper.pdf"
    assert result.document.page_count == 2
    assert len(result.chunks) > 2


def test_process_pdf_preserves_page_provenance(tmp_path):
    pdf_path = tmp_path / "research_paper.pdf"
    create_test_pdf(pdf_path)

    result = process_pdf(pdf_path, max_chars=300, overlap=50)

    page_numbers = {chunk.page_number for chunk in result.chunks}

    assert page_numbers == {1, 2}


def test_process_pdf_assigns_unique_sequential_chunk_ids(tmp_path):
    pdf_path = tmp_path / "research_paper.pdf"
    create_test_pdf(pdf_path)

    result = process_pdf(pdf_path, max_chars=300, overlap=50)

    indexes = [chunk.chunk_index for chunk in result.chunks]

    assert indexes == list(range(len(indexes)))
