import os
import sys
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from predict import predict

try:
    import pymupdf as fitz
except ImportError:
    import fitz

def read_pdf(file):
    doc = fitz.open(stream=file.read(), filetype="pdf")
    return "\n".join(page.get_text() for page in doc)

st.set_page_config(page_title="CampusPe Resume Matcher", layout="wide")
st.title("Resume - Job Suitability Checker")
st.caption("Score = 100 x (0.5 x P(Partial) + 1.0 x P(Suitable)). It is a model confidence blend, "
           "not a hiring probability. 'Unknown' means information is missing, not a confirmed mismatch.")

left, right = st.columns(2)
with left:
    st.subheader("Resume")
    mode = st.radio("Input type", ["Paste text", "Upload PDF"], horizontal=True)
    resume = ""
    if mode == "Paste text":
        resume = st.text_area("Resume text", height=300)
    else:
        up = st.file_uploader("Upload resume PDF", type=["pdf"])
        if up is not None:
            try:
                resume = read_pdf(up)
                st.success(f"Read {len(resume.split())} words from PDF")
                with st.expander("Extracted text"):
                    st.text(resume[:3000])
            except Exception as e:
                st.error(f"Could not read this PDF: {e}")
with right:
    st.subheader("Job description")
    jd = st.text_area("Job description text", height=300)

if st.button("Check suitability", type="primary"):
    if not resume.strip() or not jd.strip():
        st.warning("Please provide both a resume and a job description.")
    else:
        with st.spinner("Analyzing..."):
            res = predict(resume, jd)

        c1, c2, c3 = st.columns(3)
        c1.metric("Matching score (0-100)", res["score"])
        c2.metric("Suitability", res["suitability"])
        c3.metric("Model confidence", res["confidence"])

        for w in res["warnings"]:
            st.warning(w)

        a, b = st.columns(2)
        with a:
            st.markdown("**Matched skills**")
            st.write(", ".join(res["matched_skills"]) or "None detected")
            st.markdown("**Missing mandatory requirements**")
            st.write(", ".join(res["missing_mandatory_requirements"]) or "None detected")
        with b:
            st.markdown("**Experience assessment**")
            st.write(res["experience_assessment"])
            st.markdown("**Qualification assessment**")
            st.write(res["qualification_assessment"])

        st.markdown("**Prediction explanation**")
        for line in res["explanation"]:
            st.write("- " + line)
        with st.expander("Raw JSON output"):
            st.json(res)