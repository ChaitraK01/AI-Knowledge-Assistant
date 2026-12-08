
from io import BytesIO

from pypdf import PdfReader
from docx import Document


def extract_document_text(
    file_content: bytes,
    file_extension: str
) -> tuple[str, int | None]:

    if file_extension == "pdf":

        pdf_reader = PdfReader(BytesIO(file_content))

        extracted_text = "\n".join(
            page.extract_text() or ""
            for page in pdf_reader.pages
        )

        return extracted_text, len(pdf_reader.pages)

    elif file_extension == "docx":

        document = Document(BytesIO(file_content))

        extracted_text = "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
        )

        return extracted_text, None

    else:
        raise ValueError("Unsupported file type.")
