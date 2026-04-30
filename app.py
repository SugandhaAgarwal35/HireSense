"""
SemantiHire – Flask Application
================================
AI-Powered Semantic Resume Matching System

Main application entry point with all routes, authentication,
file upload handling, and NLP matching orchestration.
"""

import os
import uuid
from datetime import datetime, timezone

from flask import (
    Flask, render_template, request, redirect, url_for,
    flash, jsonify, send_from_directory,
)
from flask_login import (
    LoginManager, login_user, logout_user,
    login_required, current_user,
)
from werkzeug.utils import secure_filename

from config import Config, BASE_DIR
from models import db, User, Resume, JobDescription, MatchResult

# NLP utilities
from utils.parser import parse_resume
from utils.preprocessing import preprocess_pipeline
from utils.similarity import compute_all_scores, compute_combined_score
from utils.skills import extract_skills, find_matching_skills
from utils.explainability import generate_explanation


# ==================================================================
# App Factory
# ==================================================================

def create_app():
    """Create and configure the Flask application."""
    app = Flask(__name__)
    app.config.from_object(Config)

    # Ensure required directories exist
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    os.makedirs(os.path.join(BASE_DIR, "database"), exist_ok=True)

    # Initialize extensions
    db.init_app(app)
    login_manager = LoginManager()
    login_manager.init_app(app)
    login_manager.login_view = "login"
    login_manager.login_message_category = "info"

    @login_manager.user_loader
    def load_user(user_id):
        return db.session.get(User, int(user_id))

    # Create tables
    with app.app_context():
        db.create_all()

    # ------------------------------------------------------------------
    # Helper functions
    # ------------------------------------------------------------------

    def allowed_file(filename):
        """Check if the uploaded file has an allowed extension."""
        return "." in filename and \
            filename.rsplit(".", 1)[1].lower() in app.config["ALLOWED_EXTENSIONS"]

    # ------------------------------------------------------------------
    # Routes – Landing & Auth
    # ------------------------------------------------------------------

    @app.route("/")
    def index():
        """Landing page."""
        return render_template("index.html")

    @app.route("/register", methods=["GET", "POST"])
    def register():
        """User registration."""
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            username = request.form.get("username", "").strip()
            email = request.form.get("email", "").strip()
            password = request.form.get("password", "")
            confirm = request.form.get("confirm_password", "")

            # Validation
            if not username or not email or not password:
                flash("All fields are required.", "error")
                return render_template("register.html")

            if password != confirm:
                flash("Passwords do not match.", "error")
                return render_template("register.html")

            if len(password) < 6:
                flash("Password must be at least 6 characters.", "error")
                return render_template("register.html")

            if User.query.filter_by(username=username).first():
                flash("Username already exists.", "error")
                return render_template("register.html")

            if User.query.filter_by(email=email).first():
                flash("Email already registered.", "error")
                return render_template("register.html")

            # Create user
            user = User(username=username, email=email)
            user.set_password(password)
            db.session.add(user)
            db.session.commit()

            flash("Account created successfully! Please log in.", "success")
            return redirect(url_for("login"))

        return render_template("register.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        """User login."""
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")

            user = User.query.filter_by(username=username).first()
            if user and user.check_password(password):
                login_user(user)
                flash(f"Welcome back, {user.username}!", "success")
                next_page = request.args.get("next")
                return redirect(next_page or url_for("dashboard"))

            flash("Invalid username or password.", "error")

        return render_template("login.html")

    @app.route("/logout")
    @login_required
    def logout():
        """Log out the current user."""
        logout_user()
        flash("You have been logged out.", "info")
        return redirect(url_for("index"))

    # ------------------------------------------------------------------
    # Routes – Dashboard
    # ------------------------------------------------------------------

    @app.route("/dashboard")
    @login_required
    def dashboard():
        """Main dashboard with stats and recent activity."""
        total_resumes = Resume.query.filter_by(user_id=current_user.id).count()
        total_jds = JobDescription.query.filter_by(user_id=current_user.id).count()
        total_matches = MatchResult.query.join(Resume).filter(
            Resume.user_id == current_user.id
        ).count()

        # Recent matches
        recent_matches = (
            MatchResult.query
            .join(Resume).filter(Resume.user_id == current_user.id)
            .order_by(MatchResult.computed_at.desc())
            .limit(5)
            .all()
        )

        return render_template(
            "dashboard.html",
            total_resumes=total_resumes,
            total_jds=total_jds,
            total_matches=total_matches,
            recent_matches=recent_matches,
        )

    # ------------------------------------------------------------------
    # Routes – Resume Upload
    # ------------------------------------------------------------------

    @app.route("/upload", methods=["GET", "POST"])
    @login_required
    def upload_resume():
        """Upload one or more resumes (PDF/DOCX)."""
        if request.method == "POST":
            files = request.files.getlist("resumes")

            if not files or all(f.filename == "" for f in files):
                flash("No files selected.", "error")
                return redirect(url_for("upload_resume"))

            uploaded_count = 0
            for file in files:
                if file and file.filename and allowed_file(file.filename):
                    original_name = file.filename
                    # Generate unique filename to avoid collisions
                    ext = original_name.rsplit(".", 1)[1].lower()
                    unique_name = f"{uuid.uuid4().hex}.{ext}"
                    filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
                    file.save(filepath)

                    # Extract text from resume
                    try:
                        raw_text = parse_resume(filepath)
                    except Exception as e:
                        flash(f"Error parsing '{original_name}': {e}", "error")
                        os.remove(filepath)
                        continue

                    if not raw_text.strip():
                        flash(f"Could not extract text from '{original_name}'.", "warning")
                        os.remove(filepath)
                        continue

                    # Preprocess text
                    processed_text = preprocess_pipeline(raw_text)

                    # Extract skills
                    skills = extract_skills(raw_text)

                    # Save to database
                    resume = Resume(
                        user_id=current_user.id,
                        filename=unique_name,
                        original_name=original_name,
                        raw_text=raw_text,
                        processed_text=processed_text,
                        skills=skills,
                    )
                    db.session.add(resume)
                    uploaded_count += 1
                else:
                    if file.filename:
                        flash(f"'{file.filename}' is not a supported format (PDF/DOCX only).", "warning")

            if uploaded_count > 0:
                db.session.commit()
                flash(f"Successfully uploaded {uploaded_count} resume(s)!", "success")

            return redirect(url_for("upload_resume"))

        # GET – show upload form and existing resumes
        resumes = (
            Resume.query
            .filter_by(user_id=current_user.id)
            .order_by(Resume.uploaded_at.desc())
            .all()
        )
        return render_template("upload_resume.html", resumes=resumes)

    @app.route("/resume/<int:resume_id>/delete", methods=["POST"])
    @login_required
    def delete_resume(resume_id):
        """Delete a resume."""
        resume = Resume.query.get_or_404(resume_id)
        if resume.user_id != current_user.id:
            flash("Unauthorized.", "error")
            return redirect(url_for("upload_resume"))

        # Delete file from disk
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], resume.filename)
        if os.path.exists(filepath):
            os.remove(filepath)

        db.session.delete(resume)
        db.session.commit()
        flash("Resume deleted.", "info")
        return redirect(url_for("upload_resume"))

    # ------------------------------------------------------------------
    # Routes – Job Descriptions
    # ------------------------------------------------------------------

    @app.route("/jobs", methods=["GET", "POST"])
    @login_required
    def job_descriptions():
        """Create and manage job descriptions."""
        if request.method == "POST":
            title = request.form.get("title", "").strip()
            company = request.form.get("company", "").strip()
            raw_text = request.form.get("description", "").strip()

            if not title or not raw_text:
                flash("Title and description are required.", "error")
                return redirect(url_for("job_descriptions"))

            processed_text = preprocess_pipeline(raw_text)
            skills = extract_skills(raw_text)

            jd = JobDescription(
                user_id=current_user.id,
                title=title,
                company=company,
                raw_text=raw_text,
                processed_text=processed_text,
                skills=skills,
            )
            db.session.add(jd)
            db.session.commit()
            flash(f"Job description '{title}' added successfully!", "success")
            return redirect(url_for("job_descriptions"))

        jds = (
            JobDescription.query
            .filter_by(user_id=current_user.id)
            .order_by(JobDescription.created_at.desc())
            .all()
        )
        return render_template("job_descriptions.html", jds=jds)

    @app.route("/jobs/<int:jd_id>/delete", methods=["POST"])
    @login_required
    def delete_jd(jd_id):
        """Delete a job description and its match results."""
        jd = JobDescription.query.get_or_404(jd_id)
        if jd.user_id != current_user.id:
            flash("Unauthorized.", "error")
            return redirect(url_for("job_descriptions"))

        db.session.delete(jd)
        db.session.commit()
        flash("Job description deleted.", "info")
        return redirect(url_for("job_descriptions"))

    # ------------------------------------------------------------------
    # Routes – Matching & Results
    # ------------------------------------------------------------------

    @app.route("/match/<int:jd_id>")
    @login_required
    def match_results(jd_id):
        """
        Run semantic matching for a job description against all resumes.
        Computes all three similarity scores and stores results.
        """
        jd = JobDescription.query.get_or_404(jd_id)
        if jd.user_id != current_user.id:
            flash("Unauthorized.", "error")
            return redirect(url_for("job_descriptions"))

        resumes = Resume.query.filter_by(user_id=current_user.id).all()

        if not resumes:
            flash("No resumes uploaded yet. Upload resumes first.", "warning")
            return redirect(url_for("upload_resume"))

        # Delete previous match results for this JD
        MatchResult.query.filter_by(jd_id=jd.id).delete()

        results = []
        for resume in resumes:
            # Compute all similarity scores
            scores = compute_all_scores(resume.processed_text, jd.processed_text)
            combined = compute_combined_score(scores)

            # Skill analysis
            matching_skills = find_matching_skills(resume.skills or [], jd.skills or [])

            # Generate explanation
            explanation = generate_explanation(
                resume.processed_text,
                jd.processed_text,
                {**scores, "combined": combined},
                resume.skills or [],
                jd.skills or [],
            )

            # Store result
            match_result = MatchResult(
                resume_id=resume.id,
                jd_id=jd.id,
                tfidf_score=scores["tfidf"],
                word2vec_score=scores["word2vec"],
                transformer_score=scores["transformer"],
                combined_score=combined,
                matching_skills=matching_skills,
                explanation=explanation,
            )
            db.session.add(match_result)
            results.append(match_result)

        db.session.commit()

        # Sort results by combined score (highest first)
        results.sort(key=lambda r: r.combined_score, reverse=True)

        return render_template("results.html", jd=jd, results=results)

    @app.route("/match/<int:jd_id>/detail/<int:resume_id>")
    @login_required
    def match_detail(jd_id, resume_id):
        """Show detailed match breakdown for a specific resume-JD pair."""
        match = MatchResult.query.filter_by(
            jd_id=jd_id, resume_id=resume_id
        ).first_or_404()

        resume = Resume.query.get_or_404(resume_id)
        jd = JobDescription.query.get_or_404(jd_id)

        if resume.user_id != current_user.id:
            flash("Unauthorized.", "error")
            return redirect(url_for("dashboard"))

        return render_template(
            "detail.html",
            match=match,
            resume=resume,
            jd=jd,
            explanation=match.explanation or {},
        )

    # ------------------------------------------------------------------
    # Routes – Leaderboard
    # ------------------------------------------------------------------

    @app.route("/leaderboard")
    @login_required
    def leaderboard():
        """Show top-ranked resumes across all job descriptions."""
        # Get all match results for current user's resumes, grouped by resume
        results = (
            db.session.query(
                Resume.id,
                Resume.original_name,
                db.func.avg(MatchResult.combined_score).label("avg_score"),
                db.func.max(MatchResult.combined_score).label("max_score"),
                db.func.count(MatchResult.id).label("match_count"),
            )
            .join(MatchResult, MatchResult.resume_id == Resume.id)
            .filter(Resume.user_id == current_user.id)
            .group_by(Resume.id)
            .order_by(db.func.avg(MatchResult.combined_score).desc())
            .all()
        )

        return render_template("leaderboard.html", results=results)

    # ------------------------------------------------------------------
    # Routes – API (JSON)
    # ------------------------------------------------------------------

    @app.route("/api/match", methods=["POST"])
    @login_required
    def api_match():
        """JSON API endpoint for programmatic matching."""
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400

        jd_id = data.get("jd_id")
        if not jd_id:
            return jsonify({"error": "jd_id is required"}), 400

        jd = JobDescription.query.get(jd_id)
        if not jd or jd.user_id != current_user.id:
            return jsonify({"error": "Job description not found"}), 404

        resumes = Resume.query.filter_by(user_id=current_user.id).all()
        results = []

        for resume in resumes:
            scores = compute_all_scores(resume.processed_text, jd.processed_text)
            combined = compute_combined_score(scores)
            matching_skills = find_matching_skills(resume.skills or [], jd.skills or [])

            results.append({
                "resume_id": resume.id,
                "resume_name": resume.original_name,
                "tfidf_score": round(scores["tfidf"] * 100, 1),
                "word2vec_score": round(scores["word2vec"] * 100, 1),
                "transformer_score": round(scores["transformer"] * 100, 1),
                "combined_score": round(combined * 100, 1),
                "matching_skills": matching_skills,
            })

        results.sort(key=lambda r: r["combined_score"], reverse=True)
        return jsonify({"jd_title": jd.title, "results": results})

    return app


# ==================================================================
# Entry point
# ==================================================================
app = create_app()

if __name__ == "__main__":
    app.run(debug=True, port=5000)
