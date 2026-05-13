# agents/recruiter_agent.py

import google.generativeai as genai

# Configure Gemini API
genai.configure(api_key="YOUR_API_KEY")

# Load Gemini model
model = genai.GenerativeModel("gemini-1.5-flash")

def generate_recruiter_feedback(
    resume_text,
    jd_text,
    matched_skills,
    missing_skills
):

    prompt = f"""

    You are an AI recruiter.

    Analyze the candidate based on:

    Resume:
    {resume_text}

    Job Description:
    {jd_text}

    Matched Skills:
    {matched_skills}

    Missing Skills:
    {missing_skills}

    Provide:
    1. Candidate strengths
    2. Candidate weaknesses
    3. Hiring recommendation
    4. Suggested improvements

    """

    response = model.generate_content(prompt)

    return response.text