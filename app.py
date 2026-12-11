"""
Prompt Engineering Lab
======================
Upload a research paper (PDF), run the same prompts on ChatGPT and Gemini
through their APIs, compare the answers side by side, score them, and export
the results for the project report.

Run with:   streamlit run app.py
"""
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import suppress
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from llm_clients import DEFAULT_GEMINI_MODEL, DEFAULT_OPENAI_MODEL, ask
from pdf_utils import PaperReadError, extract_text, rough_token_count
from prompts import (
    DEFAULT_QUESTIONS,
    NOT_STATED,
    QA_LABELS,
    QA_STYLES,
    RUBRIC,
    SUMMARY_TECHNIQUES,
    SYSTEM_MESSAGE,
    build_prompt,
)

load_dotenv(Path(__file__).with_name(".env"))
PROVIDERS = ["ChatGPT", "Gemini"]
RESULTS_DIR = Path(__file__).parent / "results"

st.set_page_config(page_title="Prompt Engineering Lab", page_icon="??", layout="wide")

# Presentation only. All experiment controls remain native Streamlit widgets.
st.markdown("""
<style>
:root { color-scheme: dark; }
.stApp {
    background: radial-gradient(ellipse at 90% 0%, #39131a 0, transparent 45%), #09090d;
    color: #f4f1f3;
}
[data-testid="stSidebar"] {
    background: #111116;
    border-right: 1px solid #46202a;
}
[data-testid="stSidebar"] h2 { color: #ff526b; }
h1, h2, h3 { color: #faf5f6; letter-spacing: -.025em; }
h1 { border-left: 5px solid #f02d4d; padding-left: 20px !important; }
[data-testid="stCaptionContainer"] { color: #c7b9bf; }
[data-testid="stTextInput"] input {
    background: #1b1720; color: #faf5f6; border-color: #60404c;
}
[data-testid="stFileUploader"] section {
    background: #171219; border: 1px dashed #b44860; border-radius: 18px;
}
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #21131a, #131218);
    border: 1px solid #542333; border-radius: 16px; padding: 20px;
}
[data-testid="stMetricValue"] { color: #ff657d; }
[data-testid="stButton"] button, [data-testid="stDownloadButton"] button {
    background: #21141b; color: #fff4f6; border: 1px solid #a73b53;
    border-radius: 10px; transition: transform .18s ease, background .18s ease;
}
[data-testid="stButton"] button[kind="primary"] {
    background: #c51f3e; border-color: #f6516e;
}
[data-testid="stButton"] button:hover:not(:disabled),
[data-testid="stDownloadButton"] button:hover:not(:disabled) {
    background: #a91e3a; color: white; transform: translateY(-2px);
}
button:focus-visible, input:focus-visible {
    outline: 3px solid #ff8da0 !important; outline-offset: 3px;
}
[data-baseweb="tab-list"] { gap: 12px; border-bottom: 1px solid #542333; }
[data-baseweb="tab"] { color: #d7c5cc; padding: 12px 18px; }
[data-baseweb="tab"][aria-selected="true"] { color: #ff657d; }
[data-baseweb="tab-highlight"] { background: #ef3d5d; }
[data-testid="stExpander"] { background: #131116; border-color: #542333; }
[data-testid="stProgressBar"] [role="progressbar"] { accent-color: #ef3d5d; }
[data-testid="stMainBlockContainer"] { animation: lab-appear .45s ease-out both; }
@keyframes lab-appear {
    from { opacity: .5; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation: none !important; transition: none !important; transform: none !important;
    }
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state (keeps data while the user clicks around)
# ---------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("paper_text", "")
ss.setdefault("paper_name", "")
ss.setdefault("paper_id", None)
ss.setdefault("paper_error", None)
ss.setdefault("summaries", pd.DataFrame())   # one row per summary output
ss.setdefault("answers", pd.DataFrame())     # one row per Q&A output
ss.setdefault("questions", pd.DataFrame(DEFAULT_QUESTIONS))

# ---------------------------------------------------------------------------
# Sidebar: API keys and models
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("?? Settings")
    demo = st.toggle(
        "Demo mode (no API calls, no cost)",
        value=True,
        help="Returns fake answers so you can try the app without keys.",
    )
    st.subheader("ChatGPT (OpenAI)")
    openai_key = st.text_input("OpenAI API key", value=os.getenv("OPENAI_API_KEY", ""), type="password")
    openai_model = st.text_input("OpenAI model", value=os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL))
    st.subheader("Gemini (Google)")
    gemini_key = st.text_input("Gemini API key", value=os.getenv("GEMINI_API_KEY", ""), type="password")
    gemini_model = st.text_input("Gemini model", value=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL))
    workers = st.slider("Parallel requests", 1, 6, 1, help="Keep this at 1 if you get rate-limit errors.")
    st.caption("Keys stay on your computer and are only sent to OpenAI and Google.")

settings = {
    "demo": demo,
    "openai_key": openai_key,
    "openai_model": openai_model,
    "gemini_key": gemini_key,
    "gemini_model": gemini_model,
}


active_providers = [
    provider for provider, prefix in (("ChatGPT", "openai"), ("Gemini", "gemini"))
    if demo or (settings[f"{prefix}_key"].strip() and settings[f"{prefix}_model"].strip())
]
if not demo:
    missing = [provider for provider in PROVIDERS if provider not in active_providers]
    if missing:
        st.warning(f"Add an API key and model name in the sidebar to run {', '.join(missing)}.")


def model_name(provider: str) -> str:
    if demo:
        return "demo"
    return (openai_model if provider == "ChatGPT" else gemini_model).strip()


def run_jobs(jobs: list[dict]) -> list[dict]:
    """Send many prompts in parallel and show a progress bar."""
    progress = st.progress(0.0, text=f"Running 0 / {len(jobs)} prompts.")
    results = [None] * len(jobs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(ask, job["provider"], job["prompt"], settings, SYSTEM_MESSAGE): i
            for i, job in enumerate(jobs)
        }
        for done, future in enumerate(as_completed(futures), start=1):
            i = futures[future]
            try:
                result = future.result()
            except Exception:
                result = {"text": "", "seconds": 0.0, "error": "Unexpected request failure. Run this prompt again."}
            results[i] = {**jobs[i], **result}
            progress.progress(done / len(jobs), text=f"Running {done} / {len(jobs)} prompts.")
    progress.empty()
    return results


def save_csv(df: pd.DataFrame, name: str) -> None:
    run_id = uuid4().hex
    path = RESULTS_DIR / f"{name}_{datetime.now():%Y%m%d_%H%M%S}_{run_id}.csv"
    pending = path.with_suffix(".tmp")
    try:
        RESULTS_DIR.mkdir(exist_ok=True)
        df.drop(columns="prompt").to_csv(pending, index=False)
        pending.replace(path)
    except OSError:
        with suppress(OSError):
            pending.unlink(missing_ok=True)
        st.warning("The results folder could not be written. Download your CSV from Results & export.")
    else:
        st.success(f"Raw outputs saved to {path.name}.")


# ---------------------------------------------------------------------------
# Header + Step 1: upload the paper
# ---------------------------------------------------------------------------
st.title("?? Prompt Engineering Lab")
st.write(
    "Compare how **prompting techniques** change the answers of **ChatGPT** and **Gemini** "
    "on the same document. Upload a paper, run the prompts, score the outputs, export the results."
)
if demo:
    st.info("Demo mode is on: answers are fake. Turn it off in the sidebar and add API keys for real results.")

st.header("1. Upload a paper")
uploaded = st.file_uploader("PDF file", type="pdf")
paper_id = (uploaded.name, sha256(uploaded.getbuffer()).hexdigest()) if uploaded is not None else None
if paper_id != ss.paper_id:
    ss.paper_id = paper_id
    ss.paper_text = ""
    ss.paper_error = None
    ss.summaries = pd.DataFrame()
    ss.answers = pd.DataFrame()
    if uploaded is not None:
        ss.paper_name = uploaded.name
        with st.spinner("Reading PDF."):
            try:
                ss.paper_text = extract_text(uploaded)
            except PaperReadError as exc:
                ss.paper_error = str(exc)

if ss.paper_error:
    st.error(ss.paper_error)
    st.stop()
if not ss.paper_text:
    st.warning("Upload a PDF to start. Suggested paper: *Attention Is All You Need* (arxiv.org/abs/1706.03762).")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Document", ss.paper_name)
c2.metric("Characters", f"{len(ss.paper_text):,}")
c3.metric("Approx. tokens per prompt", f"{rough_token_count(ss.paper_text):,}")
with st.expander("Preview extracted text"):
    st.text(ss.paper_text[:3000] + ("." if len(ss.paper_text) > 3000 else ""))

tab_a, tab_b, tab_r = st.tabs(["2. Part A - Summaries", "3. Part B - Questions", "4. Results & export"])

# ---------------------------------------------------------------------------
# Part A: summarization techniques
# ---------------------------------------------------------------------------
with tab_a:
    st.subheader("Summarization techniques")
    chosen = st.multiselect(
        "Techniques to run",
        options=list(SUMMARY_TECHNIQUES),
        default=list(SUMMARY_TECHNIQUES),
        format_func=lambda k: f"{k} - {SUMMARY_TECHNIQUES[k]['name']}",
    )
    for key in chosen:
        t = SUMMARY_TECHNIQUES[key]
        with st.expander(f"{key} - {t['name']}: {t['description']}"):
            st.code(t["prompt"], language="text")

    n_summaries = len(chosen) * len(active_providers)
    if st.button(f"Run {n_summaries} summaries", type="primary", disabled=n_summaries == 0):
        jobs = [
            {
                "technique_id": key,
                "technique": SUMMARY_TECHNIQUES[key]["name"],
                "provider": provider,
                "model": model_name(provider),
                "prompt": build_prompt(ss.paper_text, SUMMARY_TECHNIQUES[key]["prompt"]),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
            for key in chosen
            for provider in active_providers
        ]
        df = pd.DataFrame(run_jobs(jobs))
        df["words"] = df["text"].str.split().str.len()
        for criterion in RUBRIC:
            df[criterion] = float("nan")
        ss.summary_run_id = uuid4().hex
        ss.summaries = df
        save_csv(df, "summaries")

    if not ss.summaries.empty:
        df = ss.summaries
        for key in df["technique_id"].unique():
            st.markdown(f"#### {key} - {SUMMARY_TECHNIQUES[key]['name']}")
            rows = df[df.technique_id == key]
            for col, (_, row) in zip(st.columns(len(rows)), rows.iterrows()):
                provider = row["provider"]
                with col:
                    st.caption(f"**{provider}** � {row['model']} � {row['words']} words � {row['seconds']} s")
                    if row["error"]:
                        st.error(row["error"])
                    else:
                        st.markdown(row["text"])

        st.markdown("#### Score the summaries (1 = poor, 5 = excellent)")
        st.caption(" � ".join(f"**{k}**: {v}" for k, v in RUBRIC.items()))
        score_cols = ["technique_id", "technique", "provider", "words", *RUBRIC]
        score_input = df[score_cols].assign(**dict.fromkeys(RUBRIC, float("nan")))
        edited = st.data_editor(
            score_input,
            key=f"summary_scores_{ss.summary_run_id}",
            hide_index=True,
            disabled=["technique_id", "technique", "provider", "words"],
            column_config={
                c: st.column_config.NumberColumn(c, min_value=1, max_value=5, step=1) for c in RUBRIC
            },
        )
        for c in RUBRIC:
            ss.summaries[c] = edited[c].where(df["error"].isna())

# ---------------------------------------------------------------------------
# Part B: question answering, naive vs grounded
# ---------------------------------------------------------------------------
with tab_b:
    st.subheader("Questions (edit them for your own paper)")
    st.caption("Mark a question as a *trap* if the paper does NOT contain the answer.")
    question_input = st.data_editor(
        ss.questions,
        key="question_editor",
        num_rows="dynamic",
        hide_index=True,
        column_config={
            "id": st.column_config.TextColumn("ID", width="small"),
            "question": st.column_config.TextColumn("Question", width="large"),
            "answer": st.column_config.TextColumn("Correct answer (answer key)"),
            "trap": st.column_config.CheckboxColumn("Trap?"),
        },
    )
    styles = st.multiselect(
        "Prompt styles", list(QA_STYLES), default=list(QA_STYLES),
        format_func=lambda k: f"{k} - {QA_STYLES[k]['name']}",
    )
    for key in styles:
        with st.expander(f"{key} - {QA_STYLES[key]['name']} prompt"):
            st.code(QA_STYLES[key]["prompt"], language="text")

    questions = question_input.assign(
        question=question_input["question"].fillna("").str.strip(),
        id=question_input["id"].fillna("").str.strip(),
        answer=question_input["answer"].fillna(""),
        trap=question_input["trap"].eq(True).fillna(False),
    )
    questions = questions[questions["question"] != ""]
    invalid_ids = questions["id"].eq("").any() or questions["id"].duplicated().any()
    if invalid_ids:
        st.warning("Give each question a different, non-blank ID, such as Q7.")
    n_jobs = len(questions) * len(styles) * len(active_providers)
    if st.button(f"Run {n_jobs} answers", type="primary", disabled=n_jobs == 0 or invalid_ids):
        jobs = [
            {
                "question_id": q["id"],
                "question": q["question"],
                "answer_key": q["answer"],
                "trap": bool(q["trap"]),
                "style_id": style,
                "style": QA_STYLES[style]["name"],
                "provider": provider,
                "model": model_name(provider),
                "prompt": build_prompt(ss.paper_text, QA_STYLES[style]["prompt"].format(question=q["question"])),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
            for _, q in questions.iterrows()
            for style in styles
            for provider in active_providers
        ]
        df = pd.DataFrame(run_jobs(jobs))
        df["says_not_stated"] = df["text"].str.lower().str.contains(NOT_STATED.lower())

        # Suggested label for trap questions (you should still check it).
        def suggest(row):
            if row["error"]:
                return ""
            if row["trap"]:
                return "R" if row["says_not_stated"] else "H"
            return ""

        ss.answer_suggestions = df.apply(suggest, axis=1)
        df["label"] = ss.answer_suggestions
        ss.answer_run_id = uuid4().hex
        ss.answers = df
        save_csv(df, "answers")

    if not ss.answers.empty:
        df = ss.answers
        for qid in df["question_id"].unique():
            qrows = df[df.question_id == qid]
            first = qrows.iloc[0]
            st.markdown(f"#### {qid}{' (trap)' if first['trap'] else ''}: {first['question']}")
            st.caption(f"Answer key: {first['answer_key']}")
            cols = st.columns(len(qrows))
            for col, (_, row) in zip(cols, qrows.iterrows()):
                with col:
                    st.caption(f"**{row['provider']} � {row['style']}** � {row['seconds']} s")
                    if row["error"]:
                        st.error(row["error"])
                    else:
                        st.markdown(row["text"])

        st.markdown("#### Label the answers")
        st.caption(" � ".join(f"**{k}** = {v}" for k, v in QA_LABELS.items() if k))
        st.caption("Labels for trap questions are pre-filled automatically. Check them, and label Q1-Q4 yourself using the answer key.")
        edited = st.data_editor(
            df[["question_id", "trap", "style", "provider", "answer_key", "label"]].assign(
                label=ss.answer_suggestions
            ),
            key=f"answer_labels_{ss.answer_run_id}",
            hide_index=True,
            disabled=["question_id", "trap", "style", "provider", "answer_key"],
            column_config={
                "label": st.column_config.SelectboxColumn("Label", options=list(QA_LABELS)),
            },
        )
        ss.answers["label"] = edited["label"].where(df["error"].isna(), "")

# ---------------------------------------------------------------------------
# Results and export
# ---------------------------------------------------------------------------
with tab_r:
    st.subheader("Results")
    if ss.summaries.empty and ss.answers.empty:
        st.info("Run Part A or Part B first.")

    if not ss.summaries.empty:
        df = ss.summaries.copy()
        df[list(RUBRIC)] = df[list(RUBRIC)].apply(pd.to_numeric, errors="coerce")
        df["total (max 25)"] = df[list(RUBRIC)].sum(axis=1, min_count=len(RUBRIC))
        table = df.pivot_table(index=["technique_id", "technique"], columns="provider",
                               values="total (max 25)", aggfunc="first")
        st.markdown("**Table 1 - Summary scores (total out of 25)**")
        st.dataframe(table)
        if table.notna().any().any():
            chart = table.reset_index(level="technique", drop=True)
            st.bar_chart(chart, stack=False, y_label="Total score (max 25)")
        st.markdown("**Summary length (words)**")
        st.dataframe(df.pivot_table(index="technique_id", columns="provider", values="words", aggfunc="first"))
        st.download_button("? Download summaries + scores (CSV)",
                           df.drop(columns="prompt").to_csv(index=False), "summaries_scored.csv", "text/csv")

    if not ss.answers.empty:
        df = ss.answers.copy()
        table = df.pivot_table(index="question_id", columns=["provider", "style"],
                               values="label", aggfunc="first")
        st.markdown("**Table 2 - Answer labels** (C correct � P partly � W wrong � H hallucinated � R correctly refused)")
        st.dataframe(table)

        traps = df[df["trap"] & df["error"].isna() & df["label"].isin(["H", "R"])]
        if not traps.empty:
            st.markdown("**Hallucination rate on trap questions**")
            rate = traps.assign(hallucinated=traps["label"] == "H").pivot_table(
                index="provider", columns="style", values="hallucinated", aggfunc="mean") * 100
            st.dataframe(rate.round(0).astype("Int64").astype(str) + " %")
        st.download_button("? Download answers + labels (CSV)",
                           df.drop(columns="prompt").to_csv(index=False), "answers_labeled.csv", "text/csv")

st.divider()
st.caption("Prompt Engineering Lab � course project � outputs from ChatGPT and Gemini must be checked by a human.")