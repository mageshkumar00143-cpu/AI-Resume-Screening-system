import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sample Job Description
job_description = "Looking for Python, Machine Learning, NLP, Data Analysis skills"

# Sample Resumes
resumes = {
    "Resume_1_Magesh.txt": "Python Machine Learning NLP Data Analysis Biotech Intern",
    "Resume_2_Sample.txt": "Java Developer Spring Boot SQL"
}

def clean_text(text):
    return re.sub(r'[^a-zA-Z]', ' ', text).lower()

# TF-IDF Matching
docs = [clean_text(job_description)] + [clean_text(r) for r in resumes.values()]
vectorizer = TfidfVectorizer()
tfidf = vectorizer.fit_transform(docs)

scores = cosine_similarity(tfidf[0:1], tfidf[1:]).flatten()

print("=== AI Resume Screening Results ===")
for i, (name, score) in enumerate(zip(resumes.keys(), scores)):
    print(f"{name}: {score*100:.2f}% Match")
    if score > 0.5:
        print("-> SHORTLISTED ✅")
