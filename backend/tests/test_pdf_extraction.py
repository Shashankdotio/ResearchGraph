
import pymupdf
import pytest

from app.extraction.pdf import extract_pdf


def create_test_pdf(path):
    """Generate a small PDF with two pages."""
    document = pymupdf.open()

    page1 = document.new_page()
    page1.insert_text((72, 72), "ResearchGraph PDF extraction test.")

    page2 = document.new_page()
    page2.insert_text((72, 72), "This is the second page.")

    document.save(path)
    document.close()


def test_extract_pdf_returns_page_text_and_numbers(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    create_test_pdf(pdf_path)

    result = extract_pdf(pdf_path)

    assert result.filename == "sample.pdf"
    assert result.page_count == 2
    assert result.pages[0].page_number == 1
    assert result.pages[1].page_number == 2
    assert "ResearchGraph PDF extraction test." in result.pages[0].text
    assert "This is the second page." in result.pages[1].text


def test_extract_pdf_preserves_empty_pages(tmp_path):
    pdf_path = tmp_path / "empty_page.pdf"

    document = pymupdf.open()
    document.new_page()
    document.save(pdf_path)
    document.close()

    result = extract_pdf(pdf_path)

    assert result.page_count == 1
    assert result.pages[0].page_number == 1
    assert result.pages[0].text == ""


def test_extract_pdf_rejects_missing_file(tmp_path):
    missing_path = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        extract_pdf(missing_path)


def test_extract_pdf_rejects_invalid_pdf(tmp_path):
    invalid_path = tmp_path / "invalid.pdf"
    invalid_path.write_text("This is not a PDF.")

    with pytest.raises(ValueError, match="readable PDF"):
        extract_pdf(invalid_path)
