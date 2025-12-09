# app.py
import streamlit as st
from src.predict import predict_from_files
from src.parser import extract_contact, extract_entities
from pathlib import Path
import tempfile

st.set_page_config(page_title="Smart Resume Analyzer", layout="wide")
st.title("Smart Resume Analyzer — Local & Private")

st.sidebar.header("1) Upload resume (PDF or TXT)")
uploaded = st.sidebar.file_uploader("Upload resume", type=['pdf','txt'])
jd_text = st.sidebar.text_area("2) Paste job description (required)", height=200)

if uploaded is None:
    st.info("Upload a resume file (PDF/TXT) in the sidebar and paste the job description.")
    st.stop()

if not jd_text.strip():
    st.info("Please paste the job description text in the sidebar.")
    st.stop()

# save uploaded file temporarily
tfile = tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix)
tfile.write(uploaded.getvalue())
tfile.flush()
tfile.close()

with st.spinner("Parsing and scoring..."):
    prob, matches, rtext = predict_from_files(tfile.name, jd_text)

st.header("Result")
st.metric("Job-Fit Score (0..1)", f"{prob:.3f}")

st.subheader("Top matched skills (keyword match)")
if matches:
    for s,score in matches:
        st.write(f"- {s}  (match score {score})")
else:
    st.write("No exact skill keywords matched. Consider synonyms or expand skills list.")

st.subheader("Top supporting sentences (semantic match)")
from src.features import top_supporting_sentences
sups = top_supporting_sentences(rtext, jd_text, topk=4)
for s in sups:
    st.write("-", s)

st.subheader("Extracted contacts & entities")
contacts = extract_contact(rtext)
ents = extract_entities(rtext)
st.write("Emails:", contacts.get('emails'))
st.write("Phones:", contacts.get('phones'))
st.write("Persons:", ents.get('persons')[:5])
st.write("Organizations:", ents.get('orgs')[:5])
