---
title: SkillMatch AI
emoji: 💼
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
python_version: "3.11"
---

# SkillMatch AI

## Deploy to a private Hugging Face Space

This repository is already compatible with a Gradio Space. Create a **private** Space using the Gradio SDK, then push this repository. The raw `data/` directory is intentionally ignored because the deployed app uses generated model artifacts instead.

```bash
git init
git add .
git commit -m "Deploy SkillMatch AI"
git branch -M main
git remote add space https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME
git push -u space main
```

Hugging Face installs `requirements.txt` and starts `app.py` automatically. The first build can take several minutes because PyTorch and the MiniLM model are downloaded. Keep the Space private unless redistribution permission for the dataset and its derived catalogue is confirmed.

**Find where your skills belong.** SkillMatch AI is a semester-scale machine-learning project that matches a resume and career interests against the unique job descriptions in the supplied dataset. It predicts compatibility, reports explicit skill coverage, highlights missing or unverified skills, and creates a rule-based learning roadmap.

## Run locally

Use Python 3.11 or 3.12 for the most predictable dependency support.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python app.py
```

The app loads trained artifacts at startup; it does not retrain models. The first launch downloads `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face.

## Project workflow

1. Clean the 8,000 supplied resume/job pairs without stripping technical punctuation.
2. Detect leakage: the provided files share 476 resumes.
3. Create a reproducible resume-grouped train/validation/test split.
4. Train exactly six approaches: TF–IDF cosine, TF–IDF logistic regression, TF–IDF SVM, TF–IDF random forest, MiniLM logistic regression, and MiniLM cosine.
5. Select the best method by validation macro F1 and report held-out test performance.
6. Retrieve dataset jobs with MiniLM, predict fit with the selected model, and keep skill coverage separate from compatibility.

Actual results are stored in `results.json`. The selected approach is **TF–IDF + SVM**, with held-out test accuracy **0.6746** and macro F1 **0.6744**.

## Dataset and licensing limitation

Source: [cnamuangtoun/resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit).

The dataset page did not declare a license when checked on 2026-11-29. The catalogue contains derived copies of dataset job descriptions, and the original data contains resume text. Do not publish the CSV files, `job_catalogue.json`, trained artifacts, or a public Space until the dataset owner clarifies redistribution and derivative-use permission. Catalogue entries are historical dataset descriptions, not claims of currently open vacancies.

## Academic demonstration

Explain the system in four layers: group-aware evaluation prevents identity leakage; TF–IDF/SVM predicts the labelled fit class; MiniLM retrieves semantically relevant roles from natural-language interests; deterministic rules calculate transparent skill gaps and learning steps. Compatibility is not a hiring probability, and potential skill coverage is not guaranteed eligibility.
