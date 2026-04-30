"""
SemantiHire Configuration
=========================
Central configuration for the Flask application, database, uploads, and NLP models.
"""

import os

# ------------------------------------------------------------------
# Base directory – all relative paths are resolved from here
# ------------------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))


class Config:
    """Default configuration."""

    # Flask
    SECRET_KEY = os.environ.get("SECRET_KEY", "semantihire-secret-key-change-in-production")
    DEBUG = True

    # Database (SQLite)
    DATABASE_DIR = os.path.join(BASE_DIR, "database")
    SQLALCHEMY_DATABASE_URI = f"sqlite:///{os.path.join(DATABASE_DIR, 'semantihire.db')}"
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # File uploads
    UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads", "resumes")
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB max upload
    ALLOWED_EXTENSIONS = {"pdf", "docx"}

    # NLP Model Settings
    SENTENCE_TRANSFORMER_MODEL = "all-MiniLM-L6-v2"
    WORD2VEC_MODEL = "glove-wiki-gigaword-50"  # ~66MB, lightweight pretrained embeddings

    # Similarity Weights (must sum to 1.0)
    WEIGHT_TFIDF = 0.20
    WEIGHT_WORD2VEC = 0.30
    WEIGHT_TRANSFORMER = 0.50

    # Skill extraction
    TOP_TFIDF_TERMS = 15  # Number of top TF-IDF terms to show in explanations
