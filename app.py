import streamlit as st
import pdfplumber
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

st.set_page_config(page_title="ATS Resume Analyzer", layout="centered")

st.title("📄 ATS Resume Analyzer")
st.write("Upload your resume and compare it with a job description.")

st.markdown("---")

# Upload Resume
uploaded_file = st.file_uploader("Upload Resume (PDF)", type="pdf")

# Job description
job_desc = st.text_area("Paste Job Description")

# Skills database
skills_db = [
    "python","sql","excel","tableau","power bi","pandas",
    "numpy","machine learning","statistics","data analysis",
    "deep learning","nlp","java","c++","aws","docker"
]

# Extract text from PDF
def extract_text(pdf):
    text = ""
    with pdfplumber.open(pdf) as pdf_file:
        for page in pdf_file.pages:
            text += page.extract_text()
    return text.lower()


# Analyze Button
if st.button("🔍 Analyze Resume"):

    if uploaded_file is None or job_desc == "":
        st.warning("Please upload resume and enter job description.")

    else:

        resume_text = extract_text(uploaded_file)

        # ATS score
        texts = [resume_text, job_desc]

        cv = CountVectorizer().fit_transform(texts)
        similarity = cosine_similarity(cv)[0][1]

        ats_score = round(similarity * 100, 2)

        st.subheader("📊 ATS Score")
        st.progress(int(ats_score))
        st.success(f"Match Score: {ats_score}%")

        st.markdown("---")

        # Skill Extraction
        found_skills = []

        for skill in skills_db:
            if skill in resume_text:
                found_skills.append(skill)

        st.subheader("🧠 Skills Found")

        if found_skills:
            cols = st.columns(3)
            for i, skill in enumerate(found_skills):
                cols[i % 3].success(skill.upper())
        else:
            st.warning("No major skills detected")

        st.markdown("---")

        # Missing skills
        missing_skills = []

        for skill in skills_db:
            if skill in job_desc.lower() and skill not in resume_text:
                missing_skills.append(skill)

        st.subheader("⚠ Missing Skills")

        if missing_skills:
            cols = st.columns(3)
            for i, skill in enumerate(missing_skills):
                cols[i % 3].error(skill.upper())
        else:
            st.success("No missing skills!")

        st.markdown("---")

        # Resume Suggestions
        st.subheader("💡 Resume Suggestions")

        if ats_score < 40:
            st.warning("Your resume needs major improvement for this role.")

        elif ats_score < 70:
            st.info("Your resume partially matches the job description.")

        else:
            st.success("Your resume is well optimized!")

        st.markdown("---")

        # Skill Chart
        st.subheader("📈 Skill Presence Chart")

        skill_data = pd.DataFrame({
            "Skills": skills_db,
            "Present": [1 if s in found_skills else 0 for s in skills_db]
        })

        st.bar_chart(skill_data.set_index("Skills"))