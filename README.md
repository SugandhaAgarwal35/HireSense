# SemantiHire – AI-Powered Semantic Resume Matching System

An intelligent resume matching system that uses Natural Language Processing (NLP) and semantic similarity techniques to match resumes with job descriptions, going beyond keyword matching to understand contextual meaning.

## 🚀 Features

- **Resume Upload** – Accept PDF/DOCX resumes with automatic text extraction
- **Job Description Management** – Create, store, and manage multiple job descriptions
- **Three Similarity Approaches:**
  - **TF-IDF** – Baseline term-frequency analysis with bigram support
  - **Word2Vec** – Semantic word-level similarity using GloVe embeddings
  - **Sentence Transformers** – State-of-the-art contextual embeddings (all-MiniLM-L6-v2)
- **Intelligent Ranking** – Weighted combined scoring (0–100%) with resume ranking
- **Explainability** – Score breakdowns, top keywords, skill overlap analysis
- **Skill Extraction** – 200+ predefined skills with automatic detection
- **Named Entity Recognition** – spaCy NER for organization/location extraction
- **User Authentication** – Flask-Login with secure password hashing
- **Resume Leaderboard** – Cross-JD resume ranking
- **JSON API** – Programmatic matching endpoint
- **Premium Dark UI** – Glassmorphism design with animations

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend | Python, Flask |
| Database | SQLite + SQLAlchemy |
| Auth | Flask-Login |
| NLP | NLTK, spaCy |
| ML | Scikit-learn (TF-IDF), Gensim (Word2Vec), Sentence Transformers |
| Resume Parsing | PyMuPDF (PDF), python-docx (DOCX) |
| Frontend | HTML, CSS, JavaScript |

## 📦 Setup Instructions

### 1. Clone & Navigate
```bash
cd HireSense
```

### 2. Create Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download NLP Models
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger'); nltk.download('averaged_perceptron_tagger_eng'); nltk.download('omw-1.4')"
python -m spacy download en_core_web_sm
```

### 5. Seed Sample Data (Optional)
```bash
python seed_data.py
```

### 6. Run the Application
```bash
python app.py
```

Visit **http://localhost:5000** in your browser.

**Demo Login:** `username: demo` / `password: demo123`

## 📁 Project Structure

```
HireSense/
├── app.py                  # Flask backend (routes, auth, matching)
├── config.py               # Configuration settings
├── models.py               # SQLAlchemy database models
├── seed_data.py            # Database seeder with sample data
├── requirements.txt        # Python dependencies
├── utils/
│   ├── parser.py           # PDF/DOCX text extraction
│   ├── preprocessing.py    # Text cleaning & lemmatization
│   ├── embeddings.py       # TF-IDF, Word2Vec, Transformer encoders
│   ├── similarity.py       # Cosine similarity & ranking engine
│   ├── skills.py           # Skill extraction & NER
│   └── explainability.py   # Match explanation generation
├── templates/              # Jinja2 HTML templates
├── static/css/style.css    # Premium dark theme CSS
├── static/js/main.js       # Frontend interactions
├── sample_data/            # Sample resumes & job descriptions
├── uploads/resumes/        # Uploaded resume files
└── database/               # SQLite database
```

## 🧪 How It Works

1. **Upload** resumes (PDF/DOCX) → text is extracted and preprocessed
2. **Add** job descriptions → text is cleaned and skills are extracted
3. **Match** → system computes similarity using 3 NLP approaches
4. **Rank** → resumes are scored (weighted: TF-IDF 20%, Word2Vec 30%, Transformer 50%)
5. **Explain** → view detailed breakdown with matching/missing skills and top keywords

## 📊 Similarity Weights

| Method | Weight | Description |
|--------|--------|-------------|
| TF-IDF | 20% | Term frequency baseline |
| Word2Vec | 30% | Semantic word-level similarity |
| Sentence Transformer | 50% | Deep contextual understanding |

## 📝 License

This project is for educational and portfolio purposes.
