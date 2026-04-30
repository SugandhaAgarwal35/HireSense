"""
SemantiHire – Database Models
=============================
SQLAlchemy models for users, resumes, job descriptions, and match results.
"""

from datetime import datetime, timezone
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash

# ------------------------------------------------------------------
# Database instance – imported by app.py
# ------------------------------------------------------------------
db = SQLAlchemy()


class User(UserMixin, db.Model):
    """Registered user who can upload resumes and create job descriptions."""

    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False, index=True)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(256), nullable=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    # Relationships
    resumes = db.relationship("Resume", backref="owner", lazy="dynamic", cascade="all, delete-orphan")
    job_descriptions = db.relationship("JobDescription", backref="owner", lazy="dynamic", cascade="all, delete-orphan")

    def set_password(self, password):
        """Hash and store the password."""
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        """Verify a password against the stored hash."""
        return check_password_hash(self.password_hash, password)

    def __repr__(self):
        return f"<User {self.username}>"


class Resume(db.Model):
    """An uploaded resume with extracted and processed text."""

    __tablename__ = "resumes"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    filename = db.Column(db.String(256), nullable=False)        # Secure filename on disk
    original_name = db.Column(db.String(256), nullable=False)   # Original uploaded name
    raw_text = db.Column(db.Text, nullable=False, default="")   # Raw extracted text
    processed_text = db.Column(db.Text, nullable=False, default="")  # Cleaned / preprocessed
    skills = db.Column(db.JSON, default=list)                   # Extracted skills list
    uploaded_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    # Relationships
    match_results = db.relationship("MatchResult", backref="resume", lazy="dynamic", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Resume {self.original_name}>"


class JobDescription(db.Model):
    """A job description entered or uploaded by a user."""

    __tablename__ = "job_descriptions"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    title = db.Column(db.String(200), nullable=False)
    company = db.Column(db.String(200), nullable=True, default="")
    raw_text = db.Column(db.Text, nullable=False)
    processed_text = db.Column(db.Text, nullable=False, default="")
    skills = db.Column(db.JSON, default=list)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    # Relationships
    match_results = db.relationship("MatchResult", backref="job_description", lazy="dynamic", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<JobDescription {self.title}>"


class MatchResult(db.Model):
    """Stores similarity scores between a resume and a job description."""

    __tablename__ = "match_results"

    id = db.Column(db.Integer, primary_key=True)
    resume_id = db.Column(db.Integer, db.ForeignKey("resumes.id"), nullable=False, index=True)
    jd_id = db.Column(db.Integer, db.ForeignKey("job_descriptions.id"), nullable=False, index=True)

    # Individual similarity scores (0.0 – 1.0)
    tfidf_score = db.Column(db.Float, nullable=False, default=0.0)
    word2vec_score = db.Column(db.Float, nullable=False, default=0.0)
    transformer_score = db.Column(db.Float, nullable=False, default=0.0)

    # Weighted combined score (0.0 – 1.0)
    combined_score = db.Column(db.Float, nullable=False, default=0.0)

    # Explainability data
    matching_skills = db.Column(db.JSON, default=list)   # Skills found in both resume & JD
    explanation = db.Column(db.JSON, default=dict)        # Full explanation breakdown

    computed_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    def __repr__(self):
        return f"<MatchResult resume={self.resume_id} jd={self.jd_id} score={self.combined_score:.2f}>"

    @property
    def combined_percentage(self):
        """Return the combined score as a 0–100 percentage."""
        return round(self.combined_score * 100, 1)
