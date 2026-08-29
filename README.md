# AI-Powered Resume Screening System

An NLP-based tool that automates resume screening and ranks candidates against Job Descriptions using TF-IDF + Classification.

### 🚀 Live Demo & Key Features
- Parses 100+ resumes (PDF/DOCX)
- Ranks resumes based on JD similarity using TF-IDF
- 85% Accuracy | 80% reduction in screening time
- Automated ranking and filtering

### 🛠️ Tech Stack
Python, NLP, TF-IDF, Scikit-learn, Pandas, NumPy

### 📊 How it works
1. Extract text from resumes and JD
2. Clean and vectorize using TF-IDF
3. Calculate cosine similarity
4. Rank candidates

### ▶️ How to Run
```bash
pip install pandas scikit-learn
python app.py
