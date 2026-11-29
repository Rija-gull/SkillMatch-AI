from __future__ import annotations

import html
import json
import re
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pymupdf
from scipy import sparse
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parent
ARTIFACT = joblib.load(ROOT / "best_model.joblib")
with open(ROOT / "job_catalogue.json", encoding="utf-8") as handle:
    JOBS = json.load(handle)


def normalize_job_title(title: str) -> str:
    title = clean = str(title or "").strip()
    clean = re.sub(
        r"(?i)^(?:and\s+)?(?:we\s+)?(?:are\s+)?(?:looking|seeking|hiring)\s+(?:for\s+)?(?:an?\s+)?",
        "", clean,
    ).strip(" -,:.")
    clean = re.sub(r"(?i)^(?:job|position)\s+(?:title|role)\s*:?\s*", "", clean).strip()
    if len(clean) < 3:
        clean = title
    return clean[0].upper() + clean[1:] if clean else "Dataset role"


ROLE_TITLE_RE = re.compile(
    r"(?i)\b("
    r"(?:(?:senior|sr\.?|junior|jr\.?|lead|principal|staff|associate|entry[- ]level|mid[- ]level)\s+){0,2}"
    r"(?:full[- ]stack\s+(?:software\s+)?(?:engineer|developer)|front[- ]end\s+(?:engineer|developer)|"
    r"back[- ]end\s+(?:engineer|developer)|application\s+software\s+engineer|software\s+(?:development\s+)?engineer|"
    r"software\s+developer|java\s+developer|c\+\+\s+(?:software\s+)?engineer|angular\s+developer|"
    r"data\s+(?:warehouse\s+)?engineer|data\s+analyst|business\s+(?:systems\s+)?analyst|systems\s+analyst|"
    r"financial\s+(?:reporting\s+)?analyst|accounting\s+analyst|qa\s+(?:automation\s+)?engineer|"
    r"test\s+automation\s+engineer|fpga\s+(?:design\s+)?engineer|electrical\s+engineer|electrical\s+technician|"
    r"devops\s+engineer|cloud\s+engineer|machine\s+learning\s+engineer|data\s+scientist|"
    r"project\s+manager|product\s+manager|technical\s+program\s+manager|accounting\s+manager|"
    r"accounts\s+payable\s+(?:specialist|accountant)|fund\s+accountant|property\s+accountant|"
    r"cost\s+accountant|tax\s+(?:senior\s+)?accountant|audit\s+(?:senior\s+)?accountant|"
    r"staff\s+accountant|senior\s+accountant|accountant\s+ii|accountant|bookkeeper)"
    r")\b"
)


def infer_job_title(description: str) -> str:
    text = clean = re.sub(r"\s+", " ", str(description or "")).strip()
    explicit_patterns = [
        r"(?i)\b(?:job|position)\s*(?:title|role)?\s*[:\-]\s*([^|,.;]{3,65})",
        r"(?i)\btitle\s*:\s*([^|,.;]{3,65})",
        r"(?i)\brole\s*:\s*([^|,.;]{3,65})",
    ]
    for pattern in explicit_patterns:
        match = re.search(pattern, text[:1800])
        if match:
            candidate = re.split(r"(?i)\b(?:location|duration|type|pay rate|reports to)\b", match.group(1))[0].strip(" -:")
            role_match = ROLE_TITLE_RE.search(candidate)
            if role_match:
                return role_match.group(1).strip().title().replace("C++", "C++").replace("Qa ", "QA ").replace("Fpga", "FPGA")
    match = ROLE_TITLE_RE.search(text[:5000])
    if match:
        title = match.group(1).strip().title()
        replacements = {"Sr. ": "Senior ", "Sr ": "Senior ", "Jr. ": "Junior ", "Jr ": "Junior ",
                        "Qa ": "QA ", "Fpga": "FPGA", "C++": "C++", "Devops": "DevOps"}
        for old, new in replacements.items():
            title = title.replace(old, new)
        return title
    lowered = text.lower()
    if any(term in lowered for term in ("general ledger", "month end close", "financial statements", "accounting")):
        return "Accounting Professional"
    if any(term in lowered for term in ("data pipeline", "databricks", "data warehouse", "etl", "spark")):
        return "Data Engineering Professional"
    if any(term in lowered for term in ("selenium", "test cases", "quality assurance", "software testing")):
        return "Software Quality Engineer"
    if any(term in lowered for term in ("software development", "programming", "application development", "computer science")):
        return "Software Engineering Professional"
    if any(term in lowered for term in ("business requirements", "user requirements", "business process")):
        return "Business Analysis Professional"
    return "Professional Opportunity"


for _job in JOBS:
    _title = normalize_job_title(_job.get("title", ""))
    if _title.lower().startswith("dataset role"):
        _title = infer_job_title(_job.get("description", ""))
    _job["title"] = _title
with open(ROOT / "results.json", encoding="utf-8") as handle:
    RESULTS = json.load(handle)
JOB_EMBEDDINGS = np.load(ROOT / "job_embeddings.npy")
ENCODER = SentenceTransformer(ARTIFACT["model_name"], device="cpu")
LABELS = ARTIFACT["labels"]


SKILLS = {
    "Python": ["python"], "Java": ["java"], "C++": ["c++", "cpp"],
    "C#": ["c#", "c sharp"], "JavaScript": ["javascript", "js"],
    "TypeScript": ["typescript"], "HTML": ["html"], "CSS": ["css"],
    "React": ["react", "react.js", "reactjs"], "Node.js": ["node.js", "nodejs"],
    ".NET": [".net", "dotnet"], "SQL": ["sql", "t-sql", "mysql", "postgresql"],
    "MongoDB": ["mongodb"], "Oracle": ["oracle"], "Excel": ["excel", "spreadsheets"],
    "Power BI": ["power bi", "powerbi", "dax"], "Tableau": ["tableau"],
    "Machine Learning": ["machine learning", "ml algorithms"],
    "Deep Learning": ["deep learning", "neural network"], "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"], "Pandas": ["pandas"], "NumPy": ["numpy"],
    "Scikit-learn": ["scikit-learn", "sklearn"], "Statistics": ["statistics", "statistical analysis"],
    "Data Analysis": ["data analysis", "data analytics"], "Data Visualization": ["data visualization"],
    "ETL": ["etl", "extract transform load"], "AWS": ["aws", "amazon web services"],
    "Azure": ["azure"], "GCP": ["google cloud", "gcp"], "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"], "Git": ["git", "github", "gitlab"],
    "Linux": ["linux", "unix"], "REST APIs": ["rest api", "restful"],
    "Agile": ["agile", "scrum"], "Project Management": ["project management"],
    "Communication": ["communication", "communicator"], "Leadership": ["leadership", "team lead"],
    "Problem Solving": ["problem solving", "problem-solving"],
    "Customer Service": ["customer service", "client service"],
    "Salesforce": ["salesforce"], "SAP": ["sap"], "SAS": ["sas"],
    "R": [" r programming", "language r", "using r "], "Jira": ["jira"],
}

CATEGORIES = {
    "Programming": {"Python", "Java", "C++", "C#", "JavaScript", "TypeScript", "HTML", "CSS", "R"},
    "Data analysis": {"Excel", "Power BI", "Tableau", "Statistics", "Data Analysis", "Data Visualization", "Pandas", "NumPy", "SAS"},
    "Databases": {"SQL", "MongoDB", "Oracle"},
    "AI and ML": {"Machine Learning", "Deep Learning", "TensorFlow", "PyTorch", "Scikit-learn"},
    "Technical tools": {"React", "Node.js", ".NET", "ETL", "AWS", "Azure", "GCP", "Docker", "Kubernetes", "Git", "Linux", "REST APIs", "Salesforce", "SAP", "Jira"},
    "Professional": {"Agile", "Project Management", "Communication", "Leadership", "Problem Solving", "Customer Service"},
}

LEARNING = {
    "Python": "Build a small Python automation project and practise core data structures.",
    "SQL": "Practise joins, aggregation, CTEs, and window functions on a sample database.",
    "Power BI": "Learn Power BI fundamentals, data modelling, DAX, and publish one dashboard.",
    "Tableau": "Create an interactive Tableau dashboard from a public dataset.",
    "Statistics": "Review descriptive statistics, hypothesis testing, and regression with exercises.",
    "Machine Learning": "Build an end-to-end scikit-learn project with honest validation.",
    "Docker": "Containerize a small application and document its build and run steps.",
    "AWS": "Learn core compute, storage, IAM, and deploy one small practice service.",
    "Communication": "Practise concise project explanations and evidence-based status updates.",
    "Project Management": "Learn scope, risk, scheduling, and deliver a small project plan.",
}

SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    return SPACE_RE.sub(" ", re.sub(r"<[^>]+>", " ", str(text or ""))).strip()


def skill_pattern(alias: str) -> re.Pattern:
    return re.compile(r"(?<![\w])" + re.escape(alias) + r"(?![\w])", re.I)


def extract_skills(text: str) -> list[str]:
    found = []
    padded = f" {clean_text(text).lower()} "
    for canonical, aliases in SKILLS.items():
        if any(skill_pattern(alias).search(padded) for alias in aliases):
            found.append(canonical)
    return found


def document_chunks(text: str, words_per_chunk: int = 180, max_chunks: int = 4) -> list[str]:
    words = clean_text(text).split()
    chunks = [" ".join(words[i:i + words_per_chunk]) for i in range(0, len(words), words_per_chunk)] or [""]
    if len(chunks) > max_chunks:
        indices = np.linspace(0, len(chunks) - 1, max_chunks).round().astype(int)
        chunks = [chunks[i] for i in indices]
    return chunks


def encode_document(text: str) -> np.ndarray:
    chunks = document_chunks(text)
    vectors = ENCODER.encode(chunks, batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
    vector = vectors.mean(axis=0)
    return (vector / max(float(np.linalg.norm(vector)), 1e-12)).astype(np.float32)


def pair_tfidf(resume: str, job: str):
    vectorizer = ARTIFACT["tfidf_vectorizer"]
    resume_v = vectorizer.transform([resume])
    job_v = vectorizer.transform([job])
    diff = resume_v - job_v
    diff.data = np.abs(diff.data)
    product = resume_v.multiply(job_v)
    cosine = np.asarray(resume_v.multiply(job_v).sum(axis=1), dtype=np.float32).ravel()
    return sparse.hstack([diff, product, sparse.csr_matrix(cosine[:, None])], format="csr"), float(cosine[0])


def predict_compatibility(resume: str, job: str, resume_embedding=None, job_embedding=None) -> str:
    approach = ARTIFACT["approach"]
    if approach.startswith("TF-IDF"):
        features, similarity = pair_tfidf(resume, job)
        if approach.endswith("cosine similarity"):
            low, high = ARTIFACT["tfidf_thresholds"]
            index = 0 if similarity < low else 1 if similarity < high else 2
        else:
            index = int(ARTIFACT["classifier"].predict(features)[0])
    else:
        resume_embedding = resume_embedding if resume_embedding is not None else encode_document(resume)
        job_embedding = job_embedding if job_embedding is not None else encode_document(job)
        cosine = float(resume_embedding @ job_embedding)
        if approach.endswith("cosine similarity"):
            low, high = ARTIFACT["minilm_thresholds"]
            index = 0 if cosine < low else 1 if cosine < high else 2
        else:
            features = np.hstack([np.abs(resume_embedding-job_embedding), resume_embedding*job_embedding, [cosine]])[None, :]
            index = int(ARTIFACT["classifier"].predict(features)[0])
    return LABELS[index]


def extract_experience(text: str) -> str:
    matches = re.findall(r"(?i)\b(\d{1,2})\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?experience", text or "")
    return f"{max(map(int, matches))} years stated" if matches else "Unable to determine"


def requirement_experience(text: str) -> str:
    match = re.search(r"(?i)(?:minimum\s+of\s+|at least\s+)?(\d{1,2})\s*\+?\s*(?:years?|yrs?)(?:\s+of)?\s+(?:professional\s+)?experience", text or "")
    return f"{match.group(1)} years" if match else "Not specified"


def tags(items: list[str], kind="match") -> str:
    if not items:
        return '<span class="muted">None identified</span>'
    return "".join(f'<span class="skill-tag {kind}">{html.escape(item)}</span>' for item in items)


def status_class(label: str) -> str:
    return {"Good Fit": "positive", "Potential Fit": "warning", "No Fit": "negative"}.get(label, "neutral")


def extract_pdf(file_path):
    if not file_path:
        return "", '<div class="notice">Upload a text-based PDF to extract its content.</div>'
    try:
        document = pymupdf.open(file_path)
        if document.page_count == 0:
            raise ValueError("The PDF has no pages.")
        text = "\n".join(page.get_text("text") for page in document).strip()
        document.close()
        if len(text) < 40:
            return "", '<div class="notice warning-box">No readable text was found. This may be a scanned PDF; enter the profile manually.</div>'
        return text, f'<div class="notice success-box">Extracted {len(text):,} characters. Review the text before analysis.</div>'
    except Exception:
        return "", '<div class="notice error-box">This PDF could not be read. Try another text-based PDF or use manual input.</div>'


def recommend(resume: str, interests: str, limit: int = 5):
    resume_embedding = encode_document(resume)
    interest_embedding = encode_document(interests)
    interest_scores = JOB_EMBEDDINGS @ interest_embedding
    resume_scores = JOB_EMBEDDINGS @ resume_embedding
    candidate_ids = np.argsort(interest_scores)[::-1][:30]
    relative_floor = max(0.12, float(np.percentile(interest_scores, 65)))
    user_skills = set(extract_skills(resume))
    ranked = []
    for idx in candidate_ids:
        if float(interest_scores[idx]) < relative_floor:
            continue
        job = JOBS[int(idx)]
        required = set(extract_skills(job["description"]))
        matching = sorted(user_skills & required)
        missing = sorted(required - user_skills)
        coverage = (100 * len(matching) / len(required)) if required else None
        coverage_term = (coverage / 100) if coverage is not None else 0.0
        score = 0.55 * ((float(interest_scores[idx]) + 1) / 2) + 0.30 * ((float(resume_scores[idx]) + 1) / 2) + 0.15 * coverage_term
        compatibility = predict_compatibility(resume, job["description"], resume_embedding, JOB_EMBEDDINGS[idx])
        ranked.append({**job, "catalogue_index": int(idx), "interest_similarity": float(interest_scores[idx]),
                       "resume_similarity": float(resume_scores[idx]), "rank_score": score,
                       "compatibility": compatibility, "coverage": coverage,
                       "matching": matching, "missing": missing,
                       "required_experience": requirement_experience(job["description"])})
    return sorted(ranked, key=lambda item: item["rank_score"], reverse=True)[:limit], sorted(user_skills)


def recommendations_html(recommendations):
    if not recommendations:
        return '<div class="empty-state"><h3>No reliable matches found</h3><p>Try describing specific roles or career domains.</p></div>'
    cards = []
    for rank, job in enumerate(recommendations, 1):
        coverage = "Unavailable" if job["coverage"] is None else f'{job["coverage"]:.0f}%'
        bar = 0 if job["coverage"] is None else job["coverage"]
        cards.append(f'''<article class="job-card">
          <div class="job-card-top"><span class="rank">{rank:02d}</span><span class="status {status_class(job['compatibility'])}">{job['compatibility']}</span></div>
          <h3>{html.escape(job['title'])}</h3>
          <p>{html.escape(job['description'][:260])}…</p>
          <div class="coverage-row"><span>Skill coverage</span><strong>{coverage}</strong></div>
          <div class="progress" role="progressbar" aria-valuenow="{bar:.0f}" aria-valuemin="0" aria-valuemax="100"><i style="width:{bar:.0f}%"></i></div>
          <div class="tag-row">{tags(job['matching'][:5], 'match')}</div>
        </article>''')
    return '<div class="job-grid">' + "".join(cards) + "</div>"


def detail_html(job, candidate_experience):
    if not job:
        return '<div class="empty-state"><p>Analyze a profile, then select a job.</p></div>'
    coverage = "Unavailable" if job["coverage"] is None else f'{job["coverage"]:.0f}%'
    return f'''<section class="detail-card">
      <div class="eyebrow">Dataset opportunity / detailed analysis</div>
      <div class="detail-head"><h2>{html.escape(job['title'])}</h2><span class="status {status_class(job['compatibility'])}">{job['compatibility']}</span></div>
      <div class="metric-strip"><div><b>{coverage}</b><span>Skill coverage</span></div><div><b>{html.escape(job['required_experience'])}</b><span>Required experience</span></div><div><b>{html.escape(candidate_experience)}</b><span>Candidate experience</span></div></div>
      <h3>Matching skills</h3><div class="tag-row">{tags(job['matching'], 'match')}</div>
      <h3>Missing or unverified skills</h3><div class="tag-row">{tags(job['missing'], 'missing')}</div>
      <details><summary>View full dataset description</summary><p class="long-copy">{html.escape(job['description'])}</p></details>
      <p class="fine-print">Compatibility is a model class, not an employment probability. “Missing” means not verified in the submitted text.</p>
    </section>'''


def roadmap_html(job):
    if not job:
        return '<div class="empty-state"><h3>Your roadmap will appear here</h3><p>Select a recommendation after analysis.</p></div>'
    missing = job["missing"]
    steps = []
    for index, skill in enumerate(missing[:6], 1):
        recommendation = LEARNING.get(skill, f"Study {skill} fundamentals, then demonstrate it in a small portfolio task.")
        steps.append(f'<article class="learning-step"><span>{index:02d}</span><div><b>{html.escape(skill)}</b><p>{html.escape(recommendation)}</p></div></article>')
    if missing:
        steps.append(f'<article class="learning-step portfolio-step"><span>{len(steps)+1:02d}</span><div><b>Portfolio proof</b><p>Combine the new skills in one relevant project and document decisions and results.</p></div></article>')
    else:
        steps.append('<article class="learning-step portfolio-step"><span>01</span><div><b>Deepen current strengths</b><p>No dictionary-based skill gap was detected. Build a role-relevant project and seek feedback.</p></div></article>')
    current = job["coverage"]
    current_text = "Unavailable" if current is None else f"{current:.0f}%"
    potential = "Unavailable" if current is None else "100%"
    missing_html = tags(missing, "missing") if missing else '<span class="skill-tag match">No explicit gaps detected</span>'
    return f'''<section class="roadmap-card">
      <div class="roadmap-title-row"><div><div class="eyebrow">Selected target / rule-based plan</div><h2>{html.escape(job['title'])}</h2></div><span class="status {status_class(job['compatibility'])}">{job['compatibility']}</span></div>
      <div class="roadmap-metrics"><article><span>Current coverage</span><b>{current_text}</b></article><article><span>Potential coverage</span><b>{potential}</b></article><article><span>Skills to verify</span><b>{len(missing)}</b></article></div>
      <div class="roadmap-section"><div class="panel-heading compact"><div><span>Gap signal</span><h3>Missing or unverified skills</h3></div></div><div class="tag-row">{missing_html}</div></div>
      <div class="roadmap-section"><div class="panel-heading compact"><div><span>Action sequence</span><h3>Recommended learning steps</h3></div></div><div class="learning-grid">{''.join(steps)}</div></div>
      <p class="fine-print roadmap-note">Potential coverage reflects identified skill terms only. It does not guarantee job eligibility or selection.</p></section>'''


def skill_chart(skills):
    counts = {category: len(set(skills) & members) for category, members in CATEGORIES.items()}
    counts = {key: value for key, value in counts.items() if value}
    fig = go.Figure()
    if counts:
        fig.add_trace(go.Pie(labels=list(counts), values=list(counts.values()), hole=.68,
                             marker_colors=["#0D9488", "#14243D", "#4F46E5", "#B45309", "#64748B", "#15803D"],
                             textinfo="label+value", hovertemplate="%{label}: %{value}<extra></extra>"))
        fig.add_annotation(text=f"<b>{len(skills)}</b><br>skills", x=.5, y=.5, showarrow=False, font_size=18)
    else:
        fig.add_annotation(text="No skills identified", x=.5, y=.5, showarrow=False)
    fig.update_layout(margin=dict(l=20, r=20, t=25, b=20), height=330, showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_family="Inter")
    return fig


def profile_html(skills, education, experience, interests):
    return f'''<section class="profile-card"><div class="eyebrow">Profile overview</div>
      <h2>Your career signal</h2><div class="tag-row">{tags(skills, 'match')}</div>
      <div class="profile-lines"><p><b>Education</b><span>{html.escape(education or 'Not specified')}</span></p>
      <p><b>Experience</b><span>{html.escape(experience)}</span></p><p><b>Career direction</b><span>{html.escape(interests)}</span></p></div></section>'''


def summary_html(skills, recs):
    coverages = [r["coverage"] for r in recs if r["coverage"] is not None]
    highest = f"{max(coverages):.0f}%" if coverages else "N/A"
    gaps = len(recs[0]["missing"]) if recs else 0
    values = [(len(skills), "Identified skills"), (len(recs), "Relevant jobs"), (highest, "Highest coverage"), (gaps, "Best-match gaps")]
    return '<div class="summary-grid">' + ''.join(f'<div class="summary-card"><b>{v}</b><span>{label}</span></div>' for v, label in values) + '</div>'


def analyze_profile(extracted, skills_text, education, work, certifications, professional, interests):
    resume = clean_text("\n".join(filter(None, [extracted, skills_text, education, work, certifications, professional])))
    interests = clean_text(interests)
    if len(resume) < 40:
        raise gr.Error("Add a readable CV or enough manual profile information before analysis.")
    if len(interests) < 3:
        raise gr.Error("Describe at least one desired role or career interest.")
    recs, skills = recommend(resume, interests)
    experience = extract_experience(resume)
    state = {"resume": resume, "interests": interests, "skills": skills, "experience": experience, "recommendations": recs}
    first = recs[0] if recs else None
    choices = [(f"{i+1}. {job['title']}", str(i)) for i, job in enumerate(recs)]
    selected = "0" if choices else None
    status = f'<div class="notice success-box">Analysis complete. {len(recs)} relevant dataset opportunities found.</div>'
    extracted_info = f'''<div class="analysis-note"><b>{len(skills)} skills identified</b><p>{html.escape(', '.join(skills) or 'No dictionary skills found')}</p><span>Candidate experience: {html.escape(experience)}</span></div>'''
    return (state, status, extracted_info, profile_html(skills, education, experience, interests),
            summary_html(skills, recs), skill_chart(skills), recommendations_html(recs), recommendations_html(recs),
            detail_html(first, experience), roadmap_html(first),
            gr.update(choices=choices, value=selected), gr.update(choices=choices, value=selected),
            gr.update(selected="jobs"))


def select_job(state, selected):
    if not state or selected is None:
        return detail_html(None, ""), roadmap_html(None), gr.update(value=None)
    try:
        job = state["recommendations"][int(selected)]
    except (IndexError, ValueError, TypeError):
        return detail_html(None, ""), roadmap_html(None), gr.update(value=None)
    return detail_html(job, state["experience"]), roadmap_html(job), gr.update(value=selected)


def select_roadmap_job(state, selected):
    if not state or selected is None:
        return roadmap_html(None), gr.update(value=None), detail_html(None, "")
    try:
        job = state["recommendations"][int(selected)]
    except (IndexError, ValueError, TypeError):
        return roadmap_html(None), gr.update(value=None), detail_html(None, "")
    return roadmap_html(job), gr.update(value=selected), detail_html(job, state["experience"])


def reset_all():
    empty_fig = skill_chart([])
    return (None, None, "", "", "", "", "", "", "",
            '<div class="notice">Add your profile to begin.</div>', "",
            '<div class="empty-state"><p>Run an analysis to populate your dashboard.</p></div>',
            '<div class="summary-grid"></div>', empty_fig,
            '<div class="empty-state"><p>No recommendations yet.</p></div>',
            '<div class="empty-state"><p>No recommendations yet.</p></div>',
            detail_html(None, ""), roadmap_html(None, ), gr.update(choices=[], value=None),
            gr.update(choices=[], value=None),
            gr.update(selected="analyzer"))


def performance_frame():
    rows = []
    for name, values in RESULTS["approaches"].items():
        rows.append({"Approach": name, "Validation macro F1": values["validation"]["f1_macro"],
                     "Test accuracy": values["test"]["accuracy"], "Test precision": values["test"]["precision_macro"],
                     "Test recall": values["test"]["recall_macro"], "Test macro F1": values["test"]["f1_macro"]})
    return pd.DataFrame(rows).round(4)


CSS = (ROOT / "style.css").read_text(encoding="utf-8")
theme = gr.themes.Base(primary_hue="teal", neutral_hue="slate", font=[gr.themes.GoogleFont("Manrope"), "sans-serif"])

with gr.Blocks(title="SkillMatch AI") as demo:
    session = gr.State()
    gr.HTML('''<header class="brandbar"><div class="brandmark"><i></i><div><b>SkillMatch AI</b><span>Career intelligence platform</span></div></div></header>''')

    with gr.Tabs(selected="analyzer", elem_classes="main-tabs") as app_tabs:
        with gr.Tab("Resume analyzer", id="analyzer"):
            gr.HTML('''<section class="hero"><div class="eyebrow">Career fit / skill evidence / next steps</div><h1>Find where your skills <em>belong.</em></h1><p>Discover relevant dataset opportunities, identify skill gaps, and plan your next professional move.</p><div class="hero-chips"><span>Resume intelligence</span><span>Dataset-backed roles</span><span>Actionable roadmap</span></div></section>''')
            with gr.Row(equal_height=False):
                with gr.Column(scale=6, elem_classes="input-panel"):
                    gr.Markdown("### Start with your profile\nUpload a text-based PDF or enter the details manually.", elem_classes="form-intro")
                    pdf = gr.File(label="PDF resume", show_label=False, file_types=[".pdf"], type="filepath",
                                  elem_classes="resume-dropzone")
                    pdf_status = gr.HTML('<div class="notice">Add your profile to begin.</div>')
                    extracted = gr.Textbox(label="Extracted resume text", lines=9, placeholder="PDF text appears here and remains editable.", elem_classes="resume-text-box")
                    with gr.Accordion("Manual profile fields", open=True, elem_classes="manual-fields"):
                        skills_input = gr.Textbox(label="Skills", placeholder="Python, SQL, Power BI, communication…")
                        education = gr.Textbox(label="Education", placeholder="BS Computer Science…")
                        work = gr.Textbox(label="Work experience", lines=4, placeholder="2 years as a data analyst…")
                        certifications = gr.Textbox(label="Certifications", placeholder="Relevant certifications…")
                        professional = gr.Textbox(label="Professional interests", placeholder="Projects, domains, responsibilities…")
                    interests = gr.Textbox(label="Desired roles and career interests", lines=3,
                                           placeholder="I am interested in entry-level data analyst and Python developer roles.",
                                           elem_classes="career-interest-box")
                    with gr.Row():
                        analyze_btn = gr.Button("Analyze profile →", variant="primary")
                        reset_btn = gr.Button("Reset", variant="secondary")
                with gr.Column(scale=4):
                    gr.HTML('''<aside class="how-card"><div class="eyebrow">How it works</div><ol><li><b>01</b><span>Read your profile and career direction</span></li><li><b>02</b><span>Retrieve semantically relevant dataset roles</span></li><li><b>03</b><span>Predict fit and compare explicit skills</span></li><li><b>04</b><span>Build a rule-based learning plan</span></li></ol><p>Private by design: uploaded files are processed for this session and are not saved by the app.</p></aside>''')
                    extracted_info = gr.HTML()

        with gr.Tab("Career dashboard", id="dashboard"):
            gr.HTML('''<section class="section-intro intro-mint"><div><div class="eyebrow">Personal career signal</div><h2>Your profile, at a glance.</h2><p>Review identified strengths, opportunity fit, and the clearest next move.</p></div><span class="section-number">01</span></section>''')
            profile_view = gr.HTML('<div class="empty-state"><p>Run an analysis to populate your dashboard.</p></div>')
            summary_view = gr.HTML()
            with gr.Row():
                with gr.Column(elem_classes="dashboard-panel"):
                    gr.HTML('''<div class="panel-heading"><div><span>Profile map</span><h3>Skill distribution</h3></div><b>Categories</b></div>''')
                    skill_plot = gr.Plot(value=skill_chart([]), show_label=False, elem_classes="skill-chart")
                with gr.Column(elem_classes="dashboard-panel"):
                    gr.HTML('''<div class="panel-heading"><div><span>Best-fit set</span><h3>Recommended opportunities</h3></div><b>Top 5</b></div>''')
                    dashboard_recs = gr.HTML('<div class="empty-state"><p>No recommendations yet.</p></div>')

        with gr.Tab("Job discovery", id="jobs"):
            gr.HTML('''<section class="section-intro intro-sky"><div><div class="eyebrow">Semantic role retrieval</div><h2>Explore relevant opportunities.</h2><p>Compare dataset roles using career-interest relevance, resume fit, and explicit skill coverage.</p></div><span class="section-number">02</span></section>''')
            gr.HTML('''<div class="panel-heading compact"><div><span>Focus role</span><h3>Choose a recommendation for detailed analysis</h3></div></div>''')
            job_selector = gr.Radio(label="Selected recommendation", show_label=False, choices=[], interactive=True,
                                    elem_classes="job-select")
            job_detail = gr.HTML(detail_html(None, ""))
            gr.HTML('''<div class="panel-heading matches-heading"><div><span>Ranked set</span><h3>All recommended opportunities</h3></div><b>Resume + interest fit</b></div>''')
            job_cards = gr.HTML('<div class="empty-state"><p>Analyze a profile to discover relevant dataset roles.</p></div>')

        with gr.Tab("Learning roadmap", id="roadmap"):
            gr.HTML('''<section class="section-intro intro-yellow"><div><div class="eyebrow">Rule-based next steps</div><h2>Turn gaps into a plan.</h2><p>Prioritize missing or unverified skills and build practical portfolio evidence.</p></div><span class="section-number">03</span></section>''')
            gr.HTML('''<div class="panel-heading compact roadmap-selector-heading"><div><span>Target role</span><h3>Choose the job this learning plan should follow</h3></div><b>Synced with discovery</b></div>''')
            roadmap_selector = gr.Radio(label="Roadmap target", show_label=False, choices=[], interactive=True,
                                        elem_classes="roadmap-select")
            roadmap = gr.HTML(roadmap_html(None))

        with gr.Tab("Model performance", id="performance"):
            gr.HTML('''<section class="section-intro intro-pink"><div><div class="eyebrow">Six evaluated approaches</div><h2>Evidence behind the system.</h2><p>Inspect actual validation and held-out test results from the executed notebook.</p></div><span class="section-number">04</span></section>''')
            gr.HTML(f'''<section class="performance-hero"><div class="eyebrow">Actual held-out evaluation</div><h2>{html.escape(RESULTS['best_model'])}</h2><p>Selected by validation macro F1. Final test accuracy: <b>{RESULTS['approaches'][RESULTS['best_model']]['test']['accuracy']:.3f}</b> · macro F1: <b>{RESULTS['approaches'][RESULTS['best_model']]['test']['f1_macro']:.3f}</b></p></section>''')
            gr.HTML('''<div class="panel-heading"><div><span>Comparable evaluation</span><h3>Performance across all approaches</h3></div><b>Macro metrics</b></div>''')
            gr.Dataframe(value=performance_frame(), interactive=False, wrap=True, show_label=False,
                         buttons=[], elem_classes="metrics-table")
            with gr.Column(elem_classes="chart-card"):
                gr.HTML('''<div class="panel-heading"><div><span>Score comparison</span><h3>Accuracy, precision, recall, and macro F1</h3></div><b>Held-out test</b></div>''')
                gr.Image(value=str(ROOT / "model_comparison.png"), show_label=False, container=False,
                         buttons=["fullscreen"], interactive=False, alt_text="Model performance comparison charts")
            with gr.Column(elem_classes="chart-card"):
                gr.HTML('''<div class="panel-heading"><div><span>Error inspection</span><h3>Confusion matrices for six approaches</h3></div><b>3 classes</b></div>''')
                gr.Image(value=str(ROOT / "confusion_matrices.png"), show_label=False, container=False,
                         buttons=["fullscreen"], interactive=False, alt_text="Six model confusion matrices")
            gr.HTML(f'''<section class="evidence-grid"><article><span>Dataset evidence</span><b>{RESULTS['dataset']['usable_rows']:,} usable pairs</b><p>{RESULTS['dataset']['unique_resumes']:,} unique resumes and {RESULTS['dataset']['unique_job_descriptions']:,} unique job descriptions. Resume-grouped evaluation prevents identity leakage.</p></article><article><span>Technique summary</span><b>Lexical + semantic signals</b><p>TF–IDF captures explicit terms. MiniLM powers semantic career-interest retrieval. Neither score is a hiring probability.</p></article><article><span>Limitations</span><b>Use results with context</b><p>The dataset has no declared license. Titles and skills use transparent rules, and catalogue entries are not live vacancies.</p></article></section>''')

    pdf.change(extract_pdf, inputs=pdf, outputs=[extracted, pdf_status])
    analysis_event = analyze_btn.click(
        analyze_profile,
        inputs=[extracted, skills_input, education, work, certifications, professional, interests],
        outputs=[session, pdf_status, extracted_info, profile_view, summary_view, skill_plot,
                 dashboard_recs, job_cards, job_detail, roadmap, job_selector, roadmap_selector, app_tabs],
    )
    analysis_event.then(
        fn=None,
        js="""() => { setTimeout(() => { const nav = document.querySelector('[role=tablist]'); if (nav) { nav.scrollIntoView({behavior:'smooth', block:'start'}); } else { window.scrollTo({top:0, behavior:'smooth'}); } }, 140); }""",
    )
    job_selector.input(select_job, inputs=[session, job_selector], outputs=[job_detail, roadmap, roadmap_selector])
    roadmap_selector.input(select_roadmap_job, inputs=[session, roadmap_selector],
                           outputs=[roadmap, job_selector, job_detail])
    reset_btn.click(reset_all, outputs=[session, pdf, extracted, skills_input, education, work, certifications,
                                       professional, interests, pdf_status, extracted_info, profile_view, summary_view,
                                       skill_plot, dashboard_recs, job_cards, job_detail, roadmap, job_selector,
                                       roadmap_selector, app_tabs])


if __name__ == "__main__":
    demo.launch(theme=theme, css=CSS)
