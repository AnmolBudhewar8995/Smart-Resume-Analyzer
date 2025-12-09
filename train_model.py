# src/train_model.py
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import joblib
from src.features import load_skills, embedding_similarity_score, keyword_skill_matches
import random

DATA_OUT = Path("data")
DATA_OUT.mkdir(parents=True, exist_ok=True)
MODEL_PATH = Path("models/jobfit_model.joblib")
MODEL_PATH.parent.mkdir(exist_ok=True)

def generate_synthetic_dataset(n=1000, seed=42):
    # Basic synthetic: construct resume_texts that contain some skills and JD
    skills = load_skills()
    jds = [
        "Looking for a data scientist with strong python, pandas, numpy, machine learning and SQL skills.",
        "Seeking a backend engineer experienced in Java, Spring Boot, PostgreSQL and Docker.",
        "Frontend developer needed with React, JavaScript, CSS and HTML expertise."
    ]
    rows = []
    random.seed(seed)
    import lorem
    for i in range(n):
        jd = random.choice(jds)
        # make resume either matching or not
        if random.random() < 0.6:
            # good fit: include some skills from jd
            contained = []
            for kw in ["python","pandas","numpy","sql","docker","react","java","javascript"]:
                if kw in jd.lower() and random.random() < 0.8:
                    contained.append(kw)
            resume_text = "I am experienced in " + ", ".join(contained) + ". " + lorem.paragraph()
            label = 1
        else:
            # not fit: random other skills
            other = random.sample(skills, k=3)
            resume_text = "Skills: " + ", ".join(other) + ". " + lorem.paragraph()
            label = 0
        rows.append({"resume": resume_text, "jd": jd, "label": label})
    df = pd.DataFrame(rows)
    df.to_csv(DATA_OUT/"labeled_dataset.csv", index=False)
    return df

def featurize_row(row):
    skills = load_skills()
    emb_sim = embedding_similarity_score(row['resume'], row['jd'])
    matches = keyword_skill_matches(row['resume'], skills)
    skill_count = len(matches)
    # crude years experience estimate: search for digits like "X years"
    import re
    m = re.search(r'(\d+)\s+years', row['resume'])
    years = int(m.group(1)) if m else 0
    return [emb_sim, skill_count, years]

def train():
    if not Path("data/labeled_dataset.csv").exists():
        print("Generating synthetic dataset...")
        generate_synthetic_dataset(800)
    df = pd.read_csv("data/labeled_dataset.csv")
    X = df.apply(lambda r: featurize_row(r), axis=1, result_type='expand')
    X.columns = ['emb_sim','skill_count','years_exp']
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:,1]
    print(classification_report(y_test, preds))
    print("AUC:", roc_auc_score(y_test, probs))
    joblib.dump({"model":clf, "feature_cols": list(X.columns)}, MODEL_PATH)
    print("Saved model to", MODEL_PATH)

if __name__ == "__main__":
    train()
