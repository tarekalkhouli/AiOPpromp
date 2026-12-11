# Prompt Engineering Lab

A small web app that compares how **prompt engineering techniques** change the answers of
**ChatGPT (OpenAI API)** and **Gemini (Google API)** on the same document.

The user uploads a research paper (PDF). The app then:

1. **Part A - Summaries:** runs 5 summarization techniques (zero-shot, role, structured,
   chain-of-thought, few-shot) on both models and shows the outputs side by side.
2. **Part B - Questions:** asks factual questions with a *naive* prompt and a *grounded* prompt
   (quote the paper, say "Not stated in the paper" if missing). It includes "trap" questions that the
   paper cannot answer, to detect hallucination.
3. **Scoring:** the user scores each summary with a 5-criterion rubric and labels each answer
   (C / P / W / H / R). Trap questions are labeled automatically.
4. **Results:** tables, a bar chart and CSV downloads ready for the project report.

---

## Project structure

| File | What it does |
| --- | --- |
| `app.py` | The web interface (Streamlit) |
| `prompts.py` | All prompt templates, default questions, rubric |
| `llm_clients.py` | Calls the OpenAI and Gemini APIs (plus a free demo mode) |
| `pdf_utils.py` | Extracts text from the uploaded PDF |
| `requirements.txt` | Python libraries to install |
| `.env.example` | Template for your API keys |
| `results/` | Every run is saved here automatically as CSV |

---

## Run locally on Windows

Install Python 3.12 from https://www.python.org/downloads/. Extract the ZIP and open
PowerShell in the `prompt-lab` folder that contains `app.py` and `requirements.txt`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost
```

Open http://localhost:8501 and leave **Demo mode** on for the first run. Press
`Ctrl+C` in the terminal to stop the app. On macOS or Linux, use
`python3 -m venv .venv` and replace the Windows virtual environment path with
`./.venv/bin/python` in the remaining commands.

### Use live models

Enter your API keys and model IDs in the sidebar, or copy the example file:

```powershell
Copy-Item .env.example .env
```

Fill in `OPENAI_API_KEY` and `GEMINI_API_KEY` in `.env`, then restart the app.
Turn off **Demo mode** when you are ready. The app runs whichever providers
have both a key and a model ID. Configure both for a side-by-side comparison.
Keep your `.env` private.

---

## How to use it

1. Leave **Demo mode** on first to try the app for free (fake answers).
2. Upload the paper. Suggested: *Attention Is All You Need*, https://arxiv.org/abs/1706.03762
   (the default questions and answer key are written for this paper).
3. **Part A tab:** click *Run summaries*, read the outputs, fill in the scores (1-5).
4. **Part B tab:** edit the questions if you use another paper, click *Run answers*,
   check the labels (label Q1-Q4 yourself using the answer key).
5. **Results tab:** download the CSV files. Use a live run for your report's model comparison.

### Cost
One full run with the default settings sends 17 prompts to each configured model.
Every prompt includes the full extracted paper. Check each provider's pricing and
quota before a live run. Start with one summary technique to test your setup.

---

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `model not found` / `404` | Model names change. Check https://developers.openai.com/api/docs/models or https://ai.google.dev/gemini-api/docs/models and type a current name in the sidebar. |
| `py` unavailable | Install Python 3.12 and reopen PowerShell. If `python --version` shows Python 3.12, use `python -m venv .venv`. |
| `requirements.txt` missing | Open PowerShell in the extracted folder containing `app.py`. |
| `No module named streamlit` | Rerun the pip install command shown above with the same virtual environment Python. |
| Package download fails | Check that the network can reach PyPI, then rerun the pip install command. |
| Port 8501 in use | Append `--server.port 8502` to the launch command and open http://localhost:8502. |
| `401` or `403` | Check the key and the model permissions in the provider's API project. |
| `429` | Check your API quota. For a temporary rate limit, wait and retry with *Parallel requests* set to 1. |
| PDF is unreadable, encrypted or empty | Try a new download, an unlocked copy or a PDF with selectable text. Run OCR for scans. |
| Could not write to `results/` | Use the download buttons under **Results & export**. |

---

## Limitations (mention these in the report)
- Outputs change between runs; run a prompt more than once if you want to measure consistency.
- Scoring is done by a human and is partly subjective.
- Well-known papers may be partly answered from the model's training data, not only from the document.
- Only text is sent to the models; figures and tables in the PDF are passed as extracted text.

## Report and experiment status

[Project report](report/Prompt-Engineering-Lab-Submission.pdf)

The saved sample in examples/demo_summaries.csv contains predefined Demo-mode responses. Live API comparison and human scoring remain pending. The PDF describes this limitation. Use live outputs and score them before drawing conclusions about model performance.
