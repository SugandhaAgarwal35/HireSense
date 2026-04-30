"""
SemantiHire – Text Preprocessing Pipeline
==========================================
Cleans, tokenizes, removes stopwords, and lemmatizes text
for downstream NLP tasks.

Pipeline:  raw text → clean → tokenize → remove stopwords → lemmatize → rejoin
"""

import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# ------------------------------------------------------------------
# Ensure required NLTK data is available
# ------------------------------------------------------------------
_NLTK_RESOURCES = ["punkt", "punkt_tab", "stopwords", "wordnet", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng", "omw-1.4"]

def _ensure_nltk_data():
    """Download NLTK resources if not already present."""
    for resource in _NLTK_RESOURCES:
        try:
            nltk.data.find(f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}" if resource in ("stopwords", "wordnet", "omw-1.4") else f"taggers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)

_ensure_nltk_data()

# ------------------------------------------------------------------
# Preloaded stopwords and lemmatizer
# ------------------------------------------------------------------
STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


# ==================================================================
# Individual preprocessing steps
# ==================================================================

def clean_text(text: str) -> str:
    """
    Clean raw text by removing noise.

    Steps:
        1. Convert to lowercase
        2. Remove URLs
        3. Remove email addresses
        4. Remove special characters and digits (keep letters & spaces)
        5. Collapse multiple spaces
    """
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)          # URLs
    text = re.sub(r"\S+@\S+\.\S+", " ", text)              # Emails
    text = re.sub(r"[^a-z\s]", " ", text)                   # Non-alpha
    text = re.sub(r"\s+", " ", text).strip()                # Collapse spaces
    return text


def tokenize(text: str) -> list[str]:
    """Tokenize text into a list of word tokens using NLTK."""
    return word_tokenize(text)


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Remove English stopwords from a token list."""
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 1]


def lemmatize(tokens: list[str]) -> list[str]:
    """Lemmatize tokens to their base form (e.g., 'running' → 'run')."""
    return [LEMMATIZER.lemmatize(t) for t in tokens]


# ==================================================================
# Full pipeline
# ==================================================================

def preprocess_pipeline(text: str) -> str:
    """
    Run the full preprocessing pipeline on raw text.

    Args:
        text: Raw text (from resume or job description).

    Returns:
        Cleaned, tokenized, stopword-removed, lemmatized text
        rejoined as a single string.
    """
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize(tokens)
    return " ".join(tokens)


def preprocess_for_skills(text: str) -> str:
    """
    Lighter preprocessing for skill extraction (keeps casing for NER).

    Only removes URLs, emails, and collapses whitespace.
    """
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
