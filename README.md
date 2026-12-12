# CodeAlpha_FAQChatbot

**CodeAlpha Artificial Intelligence Internship — Task 2: Chatbot for FAQs**

An NLP-powered FAQ Chatbot using **NLTK** for text preprocessing (tokenization, stopword removal, lemmatization) and **TF-IDF + Cosine Similarity** (`scikit-learn`) to match user queries to the most relevant answer, served via a **FastAPI** web chat UI and CLI.

## Features
- Curated FAQ dataset in `data/faqs.json`
- NLP preprocessing pipeline using NLTK (`word_tokenize`, `stopwords`, `WordNetLemmatizer`)
- Cosine similarity matching with confidence scoring and fallback suggestions
- Interactive web Chat UI + optional terminal CLI (`cli.py`)

## Setup & Run
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload
```
Open `http://127.0.0.1:8000` in your browser, or run `python cli.py` for terminal mode.
