import streamlit as st

from utils.parser import extract_text_from_pdf
from utils.preprocess import preprocess_text
from utils.similarity import calculate_similarity
from utils.extract_skills import extract_skills
from utils.semantic_similarity import calculate_semantic_similarity
from agents.recruiter_agent import generate_recruiter_feedback

st.title("AI Resume Matcher")

resume_file = st.file_uploader(
    "Upload Resume PDF",
    type=["pdf"]
)

job_description = st.text_area(
    "Paste Job Description"
)

if st.button("Analyze Resume"):

    if resume_file and job_description:

        # Extract resume text
        resume_text = extract_text_from_pdf(resume_file)

        # Preprocess text
        clean_resume = preprocess_text(resume_text)
        clean_jd = preprocess_text(job_description)

        # TF-IDF similarity
        score = calculate_similarity(
            clean_resume,
            clean_jd
        )

        st.subheader(f"Match Score: {score}%")

        # Semantic similarity
        semantic_score = calculate_semantic_similarity(
            clean_resume,
            clean_jd
        )

        st.subheader(
            f"Semantic Match Score: {semantic_score}%"
        )

        # Extract skills
        resume_skills = extract_skills(clean_resume)
        jd_skills = extract_skills(clean_jd)

        # Matched skills
        matched_skills = list(
            set(resume_skills).intersection(set(jd_skills))
        )

        # Missing skills
        missing_skills = list(
            set(jd_skills) - set(resume_skills)
        )

        st.write("### Matched Skills")
        st.write(matched_skills)

        st.write("### Missing Skills")
        st.write(missing_skills)

        # AI recruiter feedback
        feedback = generate_recruiter_feedback(
            resume_text,
            job_description,
            matched_skills,
            missing_skills
        )

        st.write("## AI Recruiter Feedback")
        st.write(feedback)

    else:
        st.warning("Please upload resume and JD.")