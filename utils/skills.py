"""
SemantiHire – Skill Extraction & NER
=====================================
Extracts skills from resumes and job descriptions using:

1. Dictionary-based matching against a curated skill list (200+ skills)
2. spaCy Named Entity Recognition for ORG, PERSON, GPE, etc.
"""

import re

# ------------------------------------------------------------------
# Predefined skill dictionary (categorized)
# ------------------------------------------------------------------
SKILL_DATABASE = {
    # Programming Languages
    "python", "java", "javascript", "typescript", "c++", "c#", "ruby", "go",
    "golang", "rust", "swift", "kotlin", "php", "scala", "r", "matlab",
    "perl", "bash", "shell", "powershell", "sql", "html", "css", "sass",
    "less", "dart", "lua", "haskell", "elixir", "clojure", "objective-c",

    # Web Frameworks & Libraries
    "react", "reactjs", "react.js", "angular", "angularjs", "vue", "vuejs",
    "vue.js", "django", "flask", "fastapi", "express", "expressjs", "nodejs",
    "node.js", "next.js", "nextjs", "nuxt", "svelte", "spring", "spring boot",
    "rails", "ruby on rails", "laravel", "asp.net", "blazor", "jquery",
    "bootstrap", "tailwind", "tailwindcss", "material ui", "chakra ui",

    # Data Science & ML
    "machine learning", "deep learning", "artificial intelligence", "ai",
    "natural language processing", "nlp", "computer vision", "neural network",
    "tensorflow", "pytorch", "keras", "scikit-learn", "sklearn", "pandas",
    "numpy", "scipy", "matplotlib", "seaborn", "plotly", "opencv",
    "hugging face", "huggingface", "transformers", "bert", "gpt",
    "langchain", "llm", "large language model", "reinforcement learning",
    "data analysis", "data science", "data engineering", "data visualization",
    "statistics", "regression", "classification", "clustering",
    "random forest", "xgboost", "gradient boosting", "svm",
    "support vector machine", "pca", "dimensionality reduction",
    "feature engineering", "model deployment", "mlops",

    # Databases
    "mysql", "postgresql", "postgres", "mongodb", "sqlite", "redis",
    "cassandra", "dynamodb", "elasticsearch", "neo4j", "oracle",
    "sql server", "mariadb", "firebase", "supabase", "couchdb",

    # Cloud & DevOps
    "aws", "amazon web services", "azure", "google cloud", "gcp",
    "docker", "kubernetes", "k8s", "terraform", "ansible", "jenkins",
    "ci/cd", "cicd", "github actions", "gitlab ci", "circleci",
    "nginx", "apache", "linux", "unix", "devops", "sre",
    "microservices", "serverless", "lambda", "cloudformation",
    "helm", "prometheus", "grafana", "datadog", "new relic",

    # Tools & Platforms
    "git", "github", "gitlab", "bitbucket", "jira", "confluence",
    "trello", "slack", "figma", "sketch", "adobe xd", "photoshop",
    "illustrator", "postman", "swagger", "graphql", "rest api",
    "restful", "grpc", "websocket", "kafka", "rabbitmq", "celery",
    "airflow", "spark", "hadoop", "hive", "tableau", "power bi",
    "looker", "snowflake", "databricks", "dbt",

    # Mobile
    "android", "ios", "react native", "flutter", "xamarin",
    "swiftui", "jetpack compose", "mobile development",

    # Testing
    "unit testing", "integration testing", "selenium", "cypress",
    "jest", "mocha", "pytest", "unittest", "tdd", "bdd",
    "test automation", "qa", "quality assurance",

    # Soft Skills
    "leadership", "communication", "teamwork", "problem solving",
    "critical thinking", "project management", "agile", "scrum",
    "kanban", "time management", "collaboration", "mentoring",
    "presentation", "negotiation", "stakeholder management",
    "strategic planning", "decision making", "analytical thinking",

    # Security
    "cybersecurity", "penetration testing", "owasp", "encryption",
    "ssl", "tls", "oauth", "jwt", "authentication", "authorization",
    "security audit", "vulnerability assessment",

    # Other
    "blockchain", "web3", "solidity", "ethereum", "smart contracts",
    "iot", "embedded systems", "fpga", "verilog", "robotics",
    "autocad", "solidworks", "3d printing", "ux design", "ui design",
    "user research", "wireframing", "prototyping", "a/b testing",
    "seo", "content management", "cms", "wordpress", "shopify",
    "erp", "sap", "salesforce", "crm", "excel", "vba",
    "technical writing", "documentation", "api design",
}

# Compile a regex pattern for multi-word skills (sorted longest first)
_SORTED_SKILLS = sorted(SKILL_DATABASE, key=len, reverse=True)
_SKILL_PATTERNS = [re.compile(r"\b" + re.escape(skill) + r"\b", re.IGNORECASE) for skill in _SORTED_SKILLS]


def extract_skills(text: str) -> list[str]:
    """
    Extract skills from text by matching against the predefined skill database.

    Args:
        text: Raw or lightly preprocessed text.

    Returns:
        Sorted list of unique matched skills (lowercase).
    """
    found = set()
    text_lower = text.lower()

    for skill, pattern in zip(_SORTED_SKILLS, _SKILL_PATTERNS):
        if pattern.search(text_lower):
            found.add(skill.lower())

    return sorted(found)


def find_matching_skills(resume_skills: list[str], jd_skills: list[str]) -> list[str]:
    """
    Find skills present in both the resume and the job description.

    Returns:
        Sorted list of overlapping skills.
    """
    return sorted(set(resume_skills) & set(jd_skills))


def compute_skill_coverage(resume_skills: list[str], jd_skills: list[str]) -> float:
    """
    Calculate the percentage of JD-required skills found in the resume.

    Returns:
        Float 0.0 – 1.0 (1.0 = all JD skills matched).
    """
    if not jd_skills:
        return 0.0
    matching = set(resume_skills) & set(jd_skills)
    return len(matching) / len(jd_skills)


def get_missing_skills(resume_skills: list[str], jd_skills: list[str]) -> list[str]:
    """
    Find skills required in the JD but missing from the resume.

    Returns:
        Sorted list of missing skills.
    """
    return sorted(set(jd_skills) - set(resume_skills))


# ==================================================================
# Named Entity Recognition (spaCy)
# ==================================================================

_nlp = None

def _load_spacy():
    """Load spaCy model (singleton)."""
    global _nlp
    if _nlp is None:
        try:
            import spacy
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("[Skills] spaCy model 'en_core_web_sm' not found. NER disabled.")
            _nlp = False  # sentinel to avoid retrying
    return _nlp


def extract_entities_ner(text: str) -> dict[str, list[str]]:
    """
    Extract named entities from text using spaCy NER.

    Returns:
        Dict mapping entity labels → list of unique entity texts.
        Example: {"ORG": ["Google", "Microsoft"], "GPE": ["San Francisco"]}
    """
    nlp = _load_spacy()
    if not nlp:
        return {}

    doc = nlp(text[:100000])  # Limit to 100k chars for performance
    entities: dict[str, set[str]] = {}
    for ent in doc.ents:
        label = ent.label_
        if label not in entities:
            entities[label] = set()
        entities[label].add(ent.text.strip())

    return {k: sorted(v) for k, v in entities.items()}
