import os
import pymupdf
from pathlib import Path

def extract_text_from_pdfs(data_folder="data/"):
    source_folder = Path(__file__).parent
    sources_path = source_folder / data_folder

    if not sources_path.exists():
        print(f"Directory not found: {sources_path}")
        return

    pdf_files = list(sources_path.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {sources_path}")
        return

    for pdf_path in pdf_files:
        try:
            print(f"Processing: {pdf_path.name}")

            with pymupdf.open(pdf_path) as doc:
                for page_num, page in enumerate(doc, start=1):
                    text = page.get_text()

                    if text.strip():
                        print(f"  Page {page_num}: {len(text)} characters")

        except Exception as e:
            print(f"Error processing {pdf_path.name}: {e}")

if __name__ == "__main__":
    extract_text_from_pdfs()
