# src/utils_io.py
from pdfminer.high_level import extract_text
from pathlib import Path

def read_pdf_text(path):
    path = Path(path)
    text = extract_text(str(path))
    return text

def read_text_file(path):
    return Path(path).read_text(encoding="utf-8", errors="ignore")
