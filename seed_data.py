"""
SemantiHire - Database Seeder
==============================
Loads sample resumes and job descriptions into the database for testing.

Usage:
    python seed_data.py
"""

import os
import sys

# Fix Windows console encoding for unicode output
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import create_app
from models import db, User, Resume, JobDescription
from utils.preprocessing import preprocess_pipeline
from utils.skills import extract_skills


def seed():
    """Seed the database with sample data."""
    app = create_app()

    with app.app_context():
        print("[*] Seeding database...")

        # ----------------------------------------------------------
        # 1. Create demo user
        # ----------------------------------------------------------
        user = User.query.filter_by(username="demo").first()
        if not user:
            user = User(username="demo", email="demo@semantihire.com")
            user.set_password("demo123")
            db.session.add(user)
            db.session.commit()
            print("  [+] Created demo user (username: demo, password: demo123)")
        else:
            print("  [i] Demo user already exists")

        # ----------------------------------------------------------
        # 2. Load sample resumes
        # ----------------------------------------------------------
        resume_dir = os.path.join(os.path.dirname(__file__), "sample_data", "resumes")
        if os.path.exists(resume_dir):
            for filename in sorted(os.listdir(resume_dir)):
                if filename.endswith(".txt"):
                    filepath = os.path.join(resume_dir, filename)
                    with open(filepath, "r", encoding="utf-8") as f:
                        raw_text = f.read()

                    # Check if already exists
                    display_name = filename.replace("_", " ").replace(".txt", "").title() + ".pdf"
                    existing = Resume.query.filter_by(
                        user_id=user.id, original_name=display_name
                    ).first()
                    if existing:
                        print(f"  [i] Resume '{display_name}' already exists, skipping")
                        continue

                    processed = preprocess_pipeline(raw_text)
                    skills = extract_skills(raw_text)

                    resume = Resume(
                        user_id=user.id,
                        filename=filename,
                        original_name=display_name,
                        raw_text=raw_text,
                        processed_text=processed,
                        skills=skills,
                    )
                    db.session.add(resume)
                    print(f"  [+] Added resume: {display_name} ({len(skills)} skills)")

        # ----------------------------------------------------------
        # 3. Load sample job descriptions
        # ----------------------------------------------------------
        jd_dir = os.path.join(os.path.dirname(__file__), "sample_data", "job_descriptions")
        if os.path.exists(jd_dir):
            for filename in sorted(os.listdir(jd_dir)):
                if filename.endswith(".txt"):
                    filepath = os.path.join(jd_dir, filename)
                    with open(filepath, "r", encoding="utf-8") as f:
                        raw_text = f.read()

                    title = filename.replace("_", " ").replace(".txt", "").title()
                    existing = JobDescription.query.filter_by(
                        user_id=user.id, title=title
                    ).first()
                    if existing:
                        print(f"  [i] JD '{title}' already exists, skipping")
                        continue

                    processed = preprocess_pipeline(raw_text)
                    skills = extract_skills(raw_text)

                    jd = JobDescription(
                        user_id=user.id,
                        title=title,
                        company="Sample Company",
                        raw_text=raw_text,
                        processed_text=processed,
                        skills=skills,
                    )
                    db.session.add(jd)
                    print(f"  [+] Added JD: {title} ({len(skills)} skills)")

        db.session.commit()
        print("\n[*] Seeding complete!")
        print("    Login with: username=demo, password=demo123")


if __name__ == "__main__":
    seed()
