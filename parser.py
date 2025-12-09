# src/parser.py
import re
from src.utils_io import read_pdf_text, read_text_file
try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
except Exception:
    spacy = None
    nlp = None

EMAIL_RE = re.compile(r'[\w\.-]+@[\w\.-]+', re.I)
PHONE_RE = re.compile(r'(\+?\d[\d\-\s]{7,}\d)', re.I)

def extract_text_from_resume(path):
    path = str(path)
    if path.lower().endswith(".pdf"):
        text = read_pdf_text(path)
    else:
        text = read_text_file(path)
    return text

def extract_contact(text):
    emails = EMAIL_RE.findall(text)
    phones = PHONE_RE.findall(text)
    return {"emails": list(dict.fromkeys(emails)), "phones": list(dict.fromkeys(phones))}

def extract_entities(text):
    if nlp is None:
        return {"persons": [], "orgs": [], "dates": []}
    doc = nlp(text)
    persons = list({ent.text for ent in doc.ents if ent.label_ == "PERSON"})
    orgs = list({ent.text for ent in doc.ents if ent.label_ == "ORG"})
    dates = list({ent.text for ent in doc.ents if ent.label_ in ("DATE",)})
    return {"persons": persons, "orgs": orgs, "dates": dates}

def split_sections(text):
    # very simple heuristic: look for common headings
    headings = ["experience","work experience","professional experience","education","skills","projects","summary","certifications"]
    lower = text.lower()
    sections = {}
    for h in headings:
        idx = lower.find(h)
        if idx != -1:
            # naive: take slice after heading until next heading or 800 chars
            sections[h] = text[idx: idx+2000]
    return sections
