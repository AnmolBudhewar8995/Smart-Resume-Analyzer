# src/features.py
import numpy as np
from sentence_transformers import SentenceTransformer
from fuzzywuzzy import fuzz
from pathlib import Path

model = SentenceTransformer("all-MiniLM-L6-v2")  # small & fast

def load_skills(skill_path="Skillsets/skill.txt"):
    skills = [s.strip().lower() for s in Path(skill_path).read_text().splitlines() if s.strip()]
    return skills

def keyword_skill_matches(resume_text, skills):
    text = resume_text.lower()
    matched = []
    for s in skills:
        # fuzzy partial ratio for robustness
        score = fuzz.partial_ratio(s, text)
        if score > 80:  # threshold adjustable
            matched.append((s, score))
    return matched

def embedding_similarity_score(resume_text, jd_text):
    # compute embedding cosine similarity between resume sentences and JD
    emb_resume = model.encode([resume_text], convert_to_numpy=True)[0]
    emb_jd = model.encode([jd_text], convert_to_numpy=True)[0]
    # cosine
    nom = np.dot(emb_resume, emb_jd)
    denom = np.linalg.norm(emb_resume) * np.linalg.norm(emb_jd)
    if denom == 0:
        return 0.0
    return float(nom/denom)

def top_supporting_sentences(resume_text, jd_text, topk=3):
    # split resume into sentences, compute sentence embedding similarity to JD, return topk sentences
    try:
        from nltk import sent_tokenize
        sents = sent_tokenize(resume_text)
    except (LookupError, ImportError):
        # fallback: split by periods
        sents = [s.strip() for s in resume_text.split('.') if s.strip()]
    if not sents:
        return []
    sent_embs = model.encode(sents, convert_to_numpy=True)
    jd_emb = model.encode([jd_text], convert_to_numpy=True)[0]
    sims = (sent_embs @ jd_emb) / (np.linalg.norm(sent_embs, axis=1) * np.linalg.norm(jd_emb) + 1e-9)
    idx = np.argsort(-sims)[:topk]
    return [sents[i] for i in idx]
