from pathlib import Path
from docling.document_converter import DocumentConverter

class PDFParser:
    def __init__(self):
        # Initialize the Docling document converter
        self.converter = DocumentConverter()

    def extract_text(self, file_path: str):
        # Check whether the PDF exists
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {file_path}")

        # Convert the PDF into Docling's structured document
        result = self.converter.convert(str(path))

        # Export the document as Markdown
        markdown_text = result.document.export_to_markdown()

        return markdown_text
    
    def parse_document(self, file_path: str):
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {file_path}")

        result = self.converter.convert(str(path))

        return result