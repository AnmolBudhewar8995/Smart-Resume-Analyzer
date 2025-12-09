# src/predict.py
import joblib
import pandas as pd
from src.features import embedding_similarity_score, keyword_skill_matches, load_skills
from src.parser import extract_text_from_resume, extract_contact, extract_entities, split_sections
MODEL_PATH = "models/jobfit_model.joblib"

def load_model():
    pkg = joblib.load(MODEL_PATH)
    return pkg['model'], pkg['feature_cols']

def featurize_resume_and_jd(resume_text, jd_text):
    skills = load_skills()
    emb_sim = embedding_similarity_score(resume_text, jd_text)
    matches = keyword_skill_matches(resume_text, skills)
    skill_count = len(matches)
    # years estimate - naive
    import re
    m = re.search(r'(\d+)\s+years', resume_text)
    years = int(m.group(1)) if m else 0
    return [emb_sim, skill_count, years], matches

def predict_from_files(resume_path, jd_text):
    model, cols = load_model()
    rtext = extract_text_from_resume(resume_path)
    feats, matches = featurize_resume_and_jd(rtext, jd_text)
    df = pd.DataFrame([feats], columns=cols)
    prob = model.predict_proba(df)[0,1]
    return prob, matches, rtext
