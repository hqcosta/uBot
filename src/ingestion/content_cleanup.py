import os
import pymupdf
from pathlib import Path
import re
from typing import List

class AIReadyPDFFormatter:
    """Format PDF text specifically for AI agent consumption."""

    def __init__(self):
        self.output = []

    def fix_hyphenation(self, text: str) -> str:
        """Fix broken words at line endings (e.g., 'exam-\nple' -> 'example')."""
        text = re.sub(r'(\w+)-\s*\n\s*(\w+)', r'\1\2', text)
        return text

    def fix_spacing(self, text: str) -> str:
        """Normalize all spacing issues."""

        text = re.sub(r' {2,}', ' ', text)

        text = re.sub(r'\s+([.,;:!?])', r'\1', text)

        text = re.sub(r'([.,;:!?])([A-Za-z])', r'\1 \2', text)

        text = '\n'.join(line.rstrip() for line in text.split('\n'))
        return text

    def fix_line_breaks(self, text: str) -> str:
        """Fix awkward line breaks while preserving intentional paragraph breaks."""
        lines = text.split('\n')
        cleaned_lines = []

        for i, line in enumerate(lines):
            line = line.strip()

            if not line:

                if cleaned_lines and cleaned_lines[-1] != '':
                    cleaned_lines.append('')
                continue


            if cleaned_lines and not self._is_new_paragraph(line, lines, i):

                cleaned_lines[-1] += ' ' + line
            else:
                cleaned_lines.append(line)


        text = '\n'.join(cleaned_lines)
        text = re.sub(r'\n{3,}', '\n\n', text)

        return text

    def _is_new_paragraph(self, line: str, all_lines: List[str], index: int) -> bool:
        """Determine if a line starts a new paragraph."""

        if not line:
            return True


        if re.match(r'^[\•\-\*\d]+[\.\)]\s', line):
            return True


        if re.match(r'^(Chapter|Section|\d+\.|\#)', line, re.IGNORECASE):
            return True


        if index > 0:
            prev_line = all_lines[index - 1].strip()
            if len(prev_line) < 60 and not prev_line.endswith((',', ';', '-')):
                return True


        if index > 0 and line[0].isupper():
            prev_line = all_lines[index - 1].strip()
            if prev_line.endswith(('.', '!', '?', ':')):
                return True

        return False

    def fix_headers_and_footers(self, text: str) -> str:
        """Remove common header/footer patterns."""
        lines = text.split('\n')
        cleaned = []

        for line in lines:

            if re.match(r'^\s*\d+\s*$', line):
                continue

            if re.match(r'^\s*(Page \d+|Copyright|©|\d{4})', line, re.IGNORECASE):
                continue
            cleaned.append(line)

        return '\n'.join(cleaned)

    def fix_unicode_issues(self, text: str) -> str:
        """Fix common Unicode and encoding issues from PDFs."""
        replacements = {
            '\ufeff': '',  # BOM
            '\u00a0': ' ',  # Non-breaking space
            '\u2018': "'",  # Left single quote
            '\u2019': "'",  # Right single quote
            '\u201c': '"',  # Left double quote
            '\u201d': '"',  # Right double quote
            '\u2013': '-',  # En dash
            '\u2014': '--', # Em dash
            '\u2026': '...', # Ellipsis
            '\u00ad': '',   # Soft hyphen
            '\ufb01': 'fi', # Ligature fi
            '\ufb02': 'fl', # Ligature fl
        }

        for old, new in replacements.items():
            text = text.replace(old, new)

        return text

    def fix_tables_and_columns(self, text: str) -> str:
        """Attempt to clean up text extracted from tables and columns."""

        text = re.sub(r'\t+', ' ', text)

        lines = text.split('\n')
        cleaned = []

        for line in lines:

            if '    ' in line:

                parts = [p.strip() for p in re.split(r'\s{4,}', line) if p.strip()]
                cleaned.extend(parts)
            else:
                cleaned.append(line)

        return '\n'.join(cleaned)

    def remove_excessive_formatting(self, text: str) -> str:
        """Remove decorative elements that don't add meaning."""

        lines = text.split('\n')
        cleaned = []

        for line in lines:

            if len(set(line.strip())) <= 2 and len(line.strip()) > 5:
                if all(c in '-_=*#~' or c.isspace() for c in line):
                    continue
            cleaned.append(line)

        return '\n'.join(cleaned)

    def clean_text_for_ai(self, text: str) -> str:
        """Apply all cleaning steps in optimal order."""
        if not text.strip():
            return ""


        text = self.fix_unicode_issues(text)
        text = self.fix_hyphenation(text)
        text = self.fix_tables_and_columns(text)
        text = self.fix_headers_and_footers(text)
        text = self.remove_excessive_formatting(text)
        text = self.fix_spacing(text)
        text = self.fix_line_breaks(text)


        text = text.strip()

        return text

    def format_for_ai_agent(self, filename: str, pages: List[str]) -> str:
        """Format document in clean, AI-friendly format."""

        header = f"=== DOCUMENT: {filename} ===\n\n"


        all_text = []
        for page_num, page_text in enumerate(pages, start=1):
            cleaned = self.clean_text_for_ai(page_text)
            if cleaned:

                all_text.append(f"[Page {page_num}]\n{cleaned}")


        full_text = '\n\n---\n\n'.join(all_text)

        return header + full_text + f"\n\n=== END OF {filename} ===\n"

    def save_to_file(self, output_path: Path):
        """Save formatted output optimized for AI processing."""
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n\n\n'.join(self.output))


        total_chars = sum(len(doc) for doc in self.output)
        print(f"\n✓ Output saved to: {output_path}")
        print(f"  Total documents: {len(self.output)}")
        print(f"  Total characters: {total_chars:,}")
        print(f"  Estimated tokens: ~{total_chars // 4:,}")


def extract_pdfs_for_ai(data_folder="data/", output_filename="ai_ready_output.txt"):
    """Extract and format PDFs specifically for AI agent consumption."""
    source_folder = Path(__file__).parent
    sources_path = source_folder / data_folder
    output_dir = source_folder / "output"

    if not sources_path.exists():
        print(f"❌ Directory not found: {sources_path}")
        return

    pdf_files = list(sources_path.glob("*.pdf"))

    if not pdf_files:
        print(f"❌ No PDF files found in {sources_path}")
        return

    formatter = AIReadyPDFFormatter()

    print(f"\n🔄 Processing {len(pdf_files)} PDF file(s) for AI agent...\n")

    for pdf_path in pdf_files:
        try:
            print(f"📄 Processing: {pdf_path.name}")

            pages_text = []

            with pymupdf.open(pdf_path) as doc:
                for page_num, page in enumerate(doc, start=1): # type: ignore
                    text = page.get_text()

                    if text.strip():
                        pages_text.append(text)

                print(f"   ✓ Extracted {len(pages_text)} page(s)")

            if pages_text:
                formatted_doc = formatter.format_for_ai_agent(pdf_path.name, pages_text)
                formatter.output.append(formatted_doc)
            else:
                print(f"   ⚠ No text content found")

        except Exception as e:
            print(f"   ❌ Error: {e}")

    if formatter.output:
        output_dir.mkdir(exist_ok=True)
        output_file = output_dir / output_filename
        formatter.save_to_file(output_file)
        print(f"\n✅ Processing complete! Ready for AI agent.")
    else:
        print("\n❌ No text was extracted from any PDFs")


if __name__ == "__main__":
    extract_pdfs_for_ai()
