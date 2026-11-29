from pathlib import Path

import pandas as pd
import streamlit as st

from app import (
    RESULTS,
    clean_text,
    detail_html,
    extract_experience,
    extract_pdf,
    performance_frame,
    profile_html,
    recommend,
    recommendations_html,
    roadmap_html,
    skill_chart,
    summary_html,
)


ROOT = Path(__file__).resolve().parent
PAGES = ["Resume analyzer", "Career dashboard", "Job discovery", "Learning roadmap", "Model performance"]

st.set_page_config(page_title="SkillMatch AI", page_icon="✦", layout="wide", initial_sidebar_state="collapsed")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,750;12..96,800&family=IBM+Plex+Mono:wght@500;600&family=Manrope:wght@400;500;600;700&display=swap');
:root{--paper:#FAF9F6;--ink:#25243D;--muted:#716f83;--purple:#7655D6;--lavender:#B49AF4;--mint:#7DE2B8;--coral:#FF9D87;--sky:#8ACBFF;--yellow:#FFD76A;--pink:#F5ACD4;--edge:#ded9d2;--card:#fffdfa}
html,body,[class*="css"]{font-family:"Manrope",sans-serif;color:var(--ink)}
.stApp{background:var(--paper)}
.block-container{max-width:1380px;padding:68px 48px 72px}
h1,h2,h3{font-family:"Bricolage Grotesque",sans-serif!important;letter-spacing:-.035em;color:var(--ink)}
.brand{display:flex;align-items:center;justify-content:center;gap:14px;padding:4px 0 22px;border-bottom:1px solid var(--edge)}
.brand-star{font-size:34px;color:var(--purple)}.brand h1{font-size:30px;margin:0;line-height:1}.brand p{font:600 10px/1.4 "IBM Plex Mono";letter-spacing:.16em;text-transform:uppercase;color:var(--purple);margin:5px 0 0}
.st-key-page{width:100%!important;max-width:900px!important;margin:16px auto 44px!important}
.st-key-page [data-testid="stRadio"]{width:100%!important;margin:0!important}
div[role="radiogroup"]{display:flex;justify-content:center;align-items:center;gap:0;width:100%;background:#fffdf9;border:1px solid var(--edge);border-radius:999px;padding:3px;margin:0 auto;box-shadow:0 12px 24px -24px rgba(37,36,61,.45)}
div[role="radiogroup"] label{flex:1;display:flex;justify-content:center;align-items:center;text-align:center;min-height:44px;padding:8px 14px;border-radius:999px;font-weight:700;color:#666477}
div[role="radiogroup"] label:has(input:checked){background:var(--purple);color:white;box-shadow:0 9px 22px -15px var(--purple)}
div[role="radiogroup"] label>div:first-child{display:none}
.hero{position:relative;border:1px solid var(--edge);border-radius:16px;padding:32px 38px;margin-bottom:32px;overflow:hidden}.hero.analyzer{background:#f7eeeb;border-color:#efc8bd}.hero.dashboard{background:#eee7ff;border-color:#d8c9ff}.hero.jobs{background:#e5f4ff;border-color:#b9dcf4}.hero.roadmap{background:#fff2be;border-color:#ead37d}.hero.performance{background:#f5e9f1;border-color:#e5bfd6}
.eyebrow{font:600 11px/1.4 "IBM Plex Mono";letter-spacing:.15em;text-transform:uppercase;color:#5e42bc;margin-bottom:14px}.eyebrow:before{content:"";display:inline-block;width:26px;height:1px;background:#55bd98;margin:0 10px 3px 0}
.hero h2{font-size:clamp(34px,4vw,58px);line-height:1.02;margin:0 0 10px}.hero p{font-size:16px;color:#625f72;margin:0;max-width:720px}.hero b{position:absolute;right:34px;top:50%;transform:translateY(-50%);font:800 62px/1 "Bricolage Grotesque";color:rgba(37,36,61,.12)}
[data-testid="stForm"],.surface{background:var(--card);border:1px solid var(--edge);border-radius:16px;padding:26px!important;box-shadow:0 28px 52px -38px rgba(37,36,61,.38)}
[data-testid="stFileUploaderDropzone"]{background:#f4efff;border:1.5px dashed var(--lavender);border-radius:12px;min-height:150px}
[data-testid="stTextArea"] textarea,[data-testid="stTextInput"] input{background:#fffdfa;border-color:#d9d4cd;border-radius:10px;min-height:46px}
[data-testid="stTextArea"] textarea:focus,[data-testid="stTextInput"] input:focus{border-color:var(--purple);box-shadow:0 0 0 3px rgba(118,85,214,.15)}
.stButton>button,.stFormSubmitButton>button{min-height:46px;border-radius:999px!important;background:var(--purple)!important;color:white!important;border:0!important;font-weight:800!important;box-shadow:0 12px 24px -16px var(--purple)}
.stButton>button:hover,.stFormSubmitButton>button:hover{transform:translateY(-1px)}
.summary-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:18px 0 26px}.summary-card{background:#fffdfa;border:1px solid var(--edge);border-radius:14px;padding:22px}.summary-card b{display:block;font:800 30px "Bricolage Grotesque"}.summary-card span{font:600 11px "IBM Plex Mono";letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
.job-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:16px}.job-card,.detail-card,.roadmap-card,.profile-card{background:#fffdfa;border:1px solid var(--edge);border-radius:16px;padding:24px;box-shadow:0 24px 48px -38px rgba(37,36,61,.45)}.job-card{border-top:4px solid var(--sky)}.job-card-top,.detail-head,.roadmap-title-row{display:flex;justify-content:space-between;align-items:flex-start;gap:18px}.job-card h3{font-size:20px;margin:16px 0 8px}.job-card p,.long-copy,.learning-step p{color:#6f6c80;line-height:1.55}.rank{font:600 12px "IBM Plex Mono";color:#268c71}.status{border-radius:999px;padding:7px 10px;font-size:11px;font-weight:800}.positive{background:#e0f5e9;color:#147048}.warning{background:#fff0d8;color:#98620c}.negative{background:#ffe4e3;color:#a53b35}.coverage-row{display:flex;justify-content:space-between;margin:16px 0 8px}.progress{height:8px;background:#e8eced;border-radius:999px;overflow:hidden}.progress i{display:block;height:100%;background:var(--mint)}
.tag-row{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}.skill-tag{display:inline-flex;padding:7px 10px;border-radius:7px;font-size:12px;font-weight:700}.skill-tag.match{background:var(--mint);color:#176d56}.skill-tag.missing{background:#ffe1da;color:#963f2d}.muted,.fine-print{color:#7c798a;font-size:12px}
.metric-strip,.roadmap-metrics{display:grid;grid-template-columns:repeat(3,1fr);border:1px solid var(--edge);border-radius:12px;overflow:hidden;margin:24px 0}.metric-strip>div,.roadmap-metrics article{padding:18px;border-right:1px solid var(--edge)}.metric-strip>div:last-child,.roadmap-metrics article:last-child{border:0}.metric-strip b,.roadmap-metrics b{display:block;font-size:20px}.metric-strip span,.roadmap-metrics span{font-size:12px;color:var(--muted)}
.profile-lines p{display:grid;grid-template-columns:150px 1fr;padding:13px 0;border-top:1px solid var(--edge)}.profile-lines span{color:#696679}.roadmap-card{border-top:5px solid var(--yellow)}.roadmap-section{margin-top:28px}.learning-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:12px}.learning-step{display:flex;gap:14px;background:#fff8dc;border:1px solid #eedb96;border-radius:12px;padding:18px}.learning-step>span{font:600 12px "IBM Plex Mono";color:#8a6c09}.learning-step p{margin:5px 0 0}.portfolio-step{background:#e8f8f1;border-color:#b8e7d4}
.notice{padding:14px 16px;border-radius:10px;background:#eaf4fb;border:1px solid #b9d9ed}.success-box{background:#eaf8f0;border-color:#b8dfc7}.error-box{background:#fff0ee;border-color:#f1b8ae}.empty-state{text-align:center;padding:46px;background:#fffdfa;border:1px dashed var(--edge);border-radius:14px}.analysis-note{background:#fff0eb;border-left:4px solid var(--coral);padding:18px;border-radius:10px}.analysis-note p{margin:5px 0}
details{margin-top:20px;border-top:1px solid var(--edge);padding-top:16px}summary{font-weight:700;cursor:pointer}
[data-testid="stDataFrame"]{border:1px solid var(--edge);border-radius:14px;overflow:hidden}
:focus-visible{outline:2px solid var(--purple)!important;outline-offset:2px}@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto!important;transition:none!important}}
@media(max-width:900px){.block-container{padding:18px}.job-grid,.summary-grid,.learning-grid{grid-template-columns:1fr}.hero b{display:none}}
</style>
<header class="brand"><span class="brand-star">✦</span><div><h1>SkillMatch AI</h1><p>Career intelligence platform</p></div></header>
""",
    unsafe_allow_html=True,
)

for key, value in {"page": PAGES[0], "analysis": None, "selected_job": 0, "pdf_text": ""}.items():
    if key not in st.session_state:
        st.session_state[key] = value


def hero(kind: str, eyebrow: str, title: str, copy: str, number: str) -> None:
    st.markdown(f'<section class="hero {kind}"><div class="eyebrow">{eyebrow}</div><h2>{title}</h2><p>{copy}</p><b>{number}</b></section>', unsafe_allow_html=True)


def selected_job():
    state = st.session_state.analysis
    if not state or not state["recommendations"]:
        return None
    index = min(st.session_state.selected_job, len(state["recommendations"]) - 1)
    return state["recommendations"][index]


if "pending_page" in st.session_state:
    st.session_state.page = st.session_state.pop("pending_page")

page = st.radio("Navigation", PAGES, key="page", horizontal=True, label_visibility="collapsed")

if page == "Resume analyzer":
    hero("analyzer", "Profile intake / career direction", "Find where your skills belong.", "Upload your CV and describe the roles you want to explore.", "01")
    with st.form("profile_form"):
        uploaded = st.file_uploader("PDF resume", type=["pdf"])
        if uploaded is not None:
            temp_path = ROOT / ".streamlit_resume.pdf"
            temp_path.write_bytes(uploaded.getbuffer())
            st.session_state.pdf_text, _ = extract_pdf(str(temp_path))
            temp_path.unlink(missing_ok=True)
            st.success(f"Resume text extracted: {len(st.session_state.pdf_text):,} characters")
        interests = st.text_area("Desired roles and career interests", placeholder="For example: backend development, data analyst, or Python developer roles…", height=120)
        submitted = st.form_submit_button("Analyze profile →", use_container_width=True)
    if submitted:
        resume = clean_text(st.session_state.pdf_text)
        direction = clean_text(interests)
        if len(resume) < 40:
            st.error("Upload a readable, text-based PDF resume before analysis.")
        elif len(direction) < 3:
            st.error("Describe at least one desired role or career interest.")
        else:
            with st.spinner("Matching your profile with dataset roles…"):
                recs, found_skills = recommend(resume, direction)
            st.session_state.analysis = {"resume": resume, "interests": direction, "skills": found_skills, "education": "Extracted from CV",
                                         "experience": extract_experience(resume), "recommendations": recs}
            st.session_state.selected_job = 0
            st.session_state.pending_page = "Job discovery"
            st.rerun()

elif page == "Career dashboard":
    hero("dashboard", "Profile evidence / overview", "See your career signal.", "Review identified skills, profile evidence, and the strongest dataset matches.", "02")
    state = st.session_state.analysis
    if not state:
        st.info("Analyze a profile first to populate the dashboard.")
    else:
        st.markdown(summary_html(state["skills"], state["recommendations"]), unsafe_allow_html=True)
        left, right = st.columns([1.1, .9])
        with left:
            st.markdown(profile_html(state["skills"], state["education"], state["experience"], state["interests"]), unsafe_allow_html=True)
        with right:
            st.plotly_chart(skill_chart(state["skills"]), use_container_width=True)
        st.markdown(recommendations_html(state["recommendations"]), unsafe_allow_html=True)

elif page == "Job discovery":
    hero("jobs", "Semantic role retrieval", "Explore relevant opportunities.", "Compare career-interest relevance, predicted fit, and explicit skill coverage.", "02")
    state = st.session_state.analysis
    if not state or not state["recommendations"]:
        st.info("Analyze a profile first to discover matching roles.")
    else:
        options = [f"{i + 1}. {job['title']}" for i, job in enumerate(state["recommendations"])]
        choice = st.selectbox("Choose a recommendation for detailed analysis", options, index=st.session_state.selected_job)
        st.session_state.selected_job = options.index(choice)
        st.markdown(detail_html(selected_job(), state["experience"]), unsafe_allow_html=True)
        st.markdown("### All relevant matches")
        st.markdown(recommendations_html(state["recommendations"]), unsafe_allow_html=True)

elif page == "Learning roadmap":
    hero("roadmap", "Rule-based next steps", "Turn gaps into a plan.", "Prioritize missing or unverified skills and build practical portfolio evidence.", "03")
    state = st.session_state.analysis
    if not state or not state["recommendations"]:
        st.info("Analyze a profile first to generate a learning roadmap.")
    else:
        options = [f"{i + 1}. {job['title']}" for i, job in enumerate(state["recommendations"])]
        choice = st.selectbox("Roadmap target", options, index=st.session_state.selected_job)
        st.session_state.selected_job = options.index(choice)
        st.markdown(roadmap_html(selected_job()), unsafe_allow_html=True)

else:
    best = RESULTS["best_model"]
    metrics = RESULTS["approaches"][best]["test"]
    hero("performance", "Held-out evaluation / model evidence", "Inspect model performance.", f"{best} achieved {metrics['accuracy']:.3f} accuracy and {metrics['f1_macro']:.3f} macro F1.", "04")
    st.dataframe(performance_frame(), use_container_width=True, hide_index=True)
    left, right = st.columns(2)
    with left:
        st.image(str(ROOT / "model_comparison.png"), caption="Accuracy and macro F1 across six approaches", use_container_width=True)
    with right:
        st.image(str(ROOT / "confusion_matrices.png"), caption="Held-out confusion matrices", use_container_width=True)
    st.warning("The dataset has no declared license. Compatibility classes are not hiring probabilities, and catalogue entries are not live vacancies.")

