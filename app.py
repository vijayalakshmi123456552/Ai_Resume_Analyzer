
import streamlit as st
import spacy
import re

from pypdf import PdfReader
from io import BytesIO

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Load NLP model
@st.cache_resource
def load_nlp():
    return spacy.load("en_core_web_sm")


nlp = load_nlp()


# Technical skills dictionary
SKILLS = [
    "python", "java", "sql", "mysql",
    "machine learning", "deep learning",
    "artificial intelligence",
    "natural language processing", "nlp",
    "data analysis", "data science",
    "pandas", "numpy", "scikit-learn",
    "tensorflow", "pytorch",
    "excel", "power bi", "tableau",
    "statistics", "matplotlib",
    "flask", "django", "streamlit",
    "html", "css", "javascript",
    "git", "github", "aws",
    "computer vision", "opencv",
    "generative ai"
]


# Extract text from PDF
def extract_resume_text(file):

    reader = PdfReader(BytesIO(file.getvalue()))

    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    return text


# NLP text preprocessing
def preprocess_text(text):

    text = text.lower()
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text)

    doc = nlp(text)

    tokens = [
        token.lemma_
        for token in doc
        if not token.is_stop
        and not token.is_punct
        and not token.is_space
    ]

    return " ".join(tokens)


# Extract skills
def extract_skills(text):

    text = text.lower()

    found = []

    for skill in SKILLS:

        pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"

        if re.search(pattern, text):
            found.append(skill)

    return sorted(set(found))


# Calculate similarity
def calculate_score(resume, job):

    documents = [
        preprocess_text(resume),
        preprocess_text(job)
    ]

    vectorizer = TfidfVectorizer()

    try:

        vectors = vectorizer.fit_transform(documents)

        score = cosine_similarity(
            vectors[0:1],
            vectors[1:2]
        )[0][0]

        return round(score * 100, 2)

    except ValueError:
        return 0.0


# Analyze resume
def analyze_resume(resume, job):

    resume_skills = extract_skills(resume)
    job_skills = extract_skills(job)

    matched = [
        skill for skill in job_skills
        if skill in resume_skills
    ]

    missing = [
        skill for skill in job_skills
        if skill not in resume_skills
    ]

    if job_skills:

        skill_score = (
            len(matched) / len(job_skills)
        ) * 100

    else:
        skill_score = 0

    similarity_score = calculate_score(resume, job)

    final_score = (
        skill_score * 0.70
        + similarity_score * 0.30
    )

    return {
        "resume_skills": resume_skills,
        "job_skills": job_skills,
        "matched": matched,
        "missing": missing,
        "skill_score": round(skill_score, 2),
        "similarity_score": similarity_score,
        "final_score": round(final_score, 2)
    }


# Streamlit application
st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)

st.title("📄 AI Resume Analyzer")

st.write(
    "Analyze your resume using Python, NLP "
    "and Natural Language Processing techniques."
)

st.divider()

st.header("Upload Your Resume")

uploaded_file = st.file_uploader(
    "Choose your resume PDF",
    type=["pdf"]
)

st.header("Enter Job Description")

job_description = st.text_area(
    "Paste the job description here",
    height=200
)


if st.button("Analyze Resume", type="primary"):

    if uploaded_file is None:

        st.error("Please upload your resume.")

    elif not job_description.strip():

        st.error("Please enter a job description.")

    else:

        try:

            with st.spinner("Analyzing resume..."):

                resume_text = extract_resume_text(
                    uploaded_file
                )

                if not resume_text.strip():
                    st.error(
                        "No readable text found in PDF. "
                        "Please upload a text-based PDF."
                    )
                    st.stop()

                result = analyze_resume(
                    resume_text,
                    job_description
                )

            st.success("Resume analysis completed!")

            st.divider()

            st.header("Analysis Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Overall Match Score",
                str(result["final_score"]) + "%"
            )

            col2.metric(
                "Skill Match",
                str(result["skill_score"]) + "%"
            )

            col3.metric(
                "Text Similarity",
                str(result["similarity_score"]) + "%"
            )

            st.progress(
                min(result["final_score"] / 100, 1.0)
            )

            st.divider()

            st.subheader("✅ Matched Skills")

            if result["matched"]:

                st.success(
                    ", ".join(result["matched"])
                )

            else:

                st.info("No matching skills found.")

            st.subheader("❌ Missing Skills")

            if result["missing"]:

                st.warning(
                    ", ".join(result["missing"])
                )

            else:

                st.success("No missing listed skills.")

            st.subheader("📚 Skills Found in Resume")

            st.write(
                ", ".join(result["resume_skills"])
                if result["resume_skills"]
                else "No listed skills found."
            )

            st.divider()

            st.header("💡 Resume Improvement Suggestions")

            if result["missing"]:

                st.write(
                    "Consider developing these job-related skills: "
                    + ", ".join(result["missing"])
                )

            if result["final_score"] < 50:

                st.write(
                    "Improve the alignment of your resume "
                    "with the target job description."
                )

            else:

                st.write(
                    "Review your project descriptions and "
                    "highlight relevant achievements."
                )

            st.write(
                "Use clear headings and measurable "
                "achievements in your resume."
            )

            st.caption(
                "The matching score is an automated estimate, "
                "not a hiring decision."
            )

        except Exception as error:

            st.error("Error: " + str(error))


st.divider()

st.caption(
    "AI Resume Analyzer | Built with Python, NLP and Streamlit"
)
