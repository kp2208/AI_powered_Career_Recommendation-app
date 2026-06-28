import re
import pandas as pd
import spacy
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load English NLP model
nlp = spacy.load("en_core_web_sm")


# 1️⃣ RESUME PARSING FUNCTION (NLP)
def extract_text_from_pdf(pdf_file):
    """Reads PDF and converts it to raw text"""
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + " "
    return text


def clean_and_extract_skills(text):
    """Uses Smart Keyword Matching to extract only relevant skills"""
    text = text.lower()

    # 🧠 Master Dictionary of Skills (Aap isme aur add kar sakte ho)
    MASTER_SKILLS = [
        "python", "java", "c++", "sql", "git", "data structures", "algorithms",
        "excel", "tableau", "powerbi", "statistics", "data analysis", "machine learning",
        "html", "css", "javascript", "react", "node.js", "mongodb", "express",
        "seo", "sem", "content marketing", "google analytics", "digital marketing",
        "tensorflow", "pytorch", "scikit-learn", "nlp", "deep learning", "ai",
        "aws", "azure", "gcp", "docker", "kubernetes", "linux", "networking",
        "cybersecurity", "ethical hacking", "firewalls", "cryptography",
        "agile", "scrum", "jira", "product management", "leadership", "communication",
        "figma", "adobe xd", "ui/ux", "solidity", "web3", "blockchain"
    ]

    extracted_skills = []
    # Check if any master skill exists in the resume text
    for skill in MASTER_SKILLS:
        if skill in text:
            # Capitalize each word for neat formatting
            extracted_skills.append(skill.title())

    # Return a clean, comma-separated string
    if not extracted_skills:
        return "Communication, Problem Solving" # Fallback if resume is totally empty

    return ", ".join(extracted_skills)

# 2️⃣ JOB RECOMMENDATION FUNCTION (COSINE SIMILARITY)
def get_job_recommendations(user_skills_text, top_n=3):
    """Compares user skills against the CSV database and returns top matches"""
    try:
        df = pd.read_csv("jobs_dataset.csv")
    except FileNotFoundError:
        return []  # Return empty if dataset missing

    # Add the user's skills as the first row in our temporary dataframe
    all_texts = [user_skills_text] + df['Skills_Required'].tolist()

    # Initialize TF-IDF Vectorizer
    # TF-IDF gives weight to rare, important skills and ignores common words
    tfidf = TfidfVectorizer(stop_words='english')

    # Create the Vector Matrix
    tfidf_matrix = tfidf.fit_transform(all_texts)

    # Calculate Cosine Similarity between User (Index 0) and all Jobs (Index 1 to N)
    cosine_sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

    # Get top N indices with highest similarity scores
    top_indices = cosine_sim.argsort()[-top_n:][::-1]

    recommendations = []
    for idx in top_indices:
        match_score = round(cosine_sim[idx] * 100, 2)
        if match_score > 0:  # Only recommend if there is at least some match
            recommendations.append({
                "Job_Title": df.iloc[idx]['Job_Title'],
                "Match_Percentage": match_score
            })

    return recommendations