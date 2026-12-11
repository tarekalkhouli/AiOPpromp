"""
All prompt templates used in the project.

Part A: five summarization techniques (A1-A5).
Part B: two question-answering styles (B1 naive, B2 grounded).

The paper text is NOT inside these templates. It is added in front of every
prompt by build_prompt(), so both models always receive the exact same input.
"""

# ---------------------------------------------------------------------------
# Part A - summarization techniques
# ---------------------------------------------------------------------------
SUMMARY_TECHNIQUES = {
    "A1": {
        "name": "Zero-shot",
        "description": "Plain instruction with no guidance (baseline).",
        "prompt": "Summarize this paper.",
    },
    "A2": {
        "name": "Role prompting",
        "description": "Gives the model a persona, an audience and a length.",
        "prompt": (
            "You are an experienced AI researcher explaining papers to first-year "
            "university students. Summarize the attached paper in about 150 words, "
            "using simple language and no unexplained technical terms."
        ),
    },
    "A3": {
        "name": "Structured output + constraints",
        "description": "Fixed headings, word limit, stay inside the document.",
        "prompt": (
            "Summarize the attached paper using exactly these five headings:\n"
            "1. Problem\n"
            "2. Proposed method\n"
            "3. Data used\n"
            "4. Key results (include the exact numbers reported)\n"
            "5. Limitations\n"
            "Use at most 200 words in total. Use only information that appears in "
            "the paper. If a heading is not covered by the paper, write "
            "\"Not stated in the paper.\""
        ),
    },
    "A4": {
        "name": "Chain-of-thought",
        "description": "Collect evidence step by step, then write.",
        "prompt": (
            "Work step by step.\n"
            "Step 1: List the 5 most important claims made in the attached paper. "
            "For each claim, name the section where it appears.\n"
            "Step 2: Using only the claims from Step 1, write a summary of about "
            "150 words.\n"
            "Show both steps in your answer."
        ),
    },
    "A5": {
        "name": "Few-shot",
        "description": "Shows one example of the desired summary style.",
        "prompt": (
            "Here is an example of the summary style I want:\n\n"
            "Example paper: \"BERT: Pre-training of Deep Bidirectional Transformers "
            "for Language Understanding\"\n"
            "Example summary: Problem: earlier language models read text in only one "
            "direction. Method: BERT pre-trains a Transformer encoder on unlabeled "
            "text by predicting hidden (masked) words using context from both sides. "
            "Results: after fine-tuning, it set new state-of-the-art results on "
            "eleven language tasks. Why it matters: one pre-trained model can be "
            "adapted to many tasks cheaply.\n\n"
            "Now write a summary of the attached paper in exactly the same style and "
            "length."
        ),
    },
}

# ---------------------------------------------------------------------------
# Part B - question answering styles
# ---------------------------------------------------------------------------
QA_STYLES = {
    "B1": {
        "name": "Naive",
        "prompt": "Answer this question about the attached paper: {question}",
    },
    "B2": {
        "name": "Grounded",
        "prompt": (
            "Answer the question using ONLY the attached paper.\n"
            "Rules:\n"
            "- Quote the exact sentence from the paper that supports your answer and "
            "name its section.\n"
            "- If the paper does not contain the answer, reply exactly: "
            "\"Not stated in the paper.\"\n"
            "- Do not use outside knowledge.\n\n"
            "Question: \"\"\"{question}\"\"\""
        ),
    },
}

NOT_STATED = "Not stated in the paper"

# Default questions for "Attention Is All You Need" (Vaswani et al., 2017).
# Users can replace them in the app when they upload a different paper.
DEFAULT_QUESTIONS = [
    {"id": "Q1", "question": "What BLEU score did the big Transformer model achieve on the WMT 2014 English-to-German translation task?", "answer": "28.4 BLEU", "trap": False},
    {"id": "Q2", "question": "How many identical layers are in the Transformer's encoder?", "answer": "6 (N = 6)", "trap": False},
    {"id": "Q3", "question": "How many attention heads does the base model use?", "answer": "8", "trap": False},
    {"id": "Q4", "question": "What hardware was used for training, and how long did the big model train?", "answer": "8 NVIDIA P100 GPUs; 3.5 days (300,000 steps)", "trap": False},
    {"id": "Q5", "question": "How much did it cost in US dollars to train the big model?", "answer": "Not stated (only FLOPs are reported)", "trap": True},
    {"id": "Q6", "question": "What score did the Transformer achieve on the GLUE benchmark?", "answer": "Not stated", "trap": True},
]

# Rubric used to score summaries (1 = poor, 5 = excellent).
RUBRIC = {
    "accuracy": "Are the stated facts correct?",
    "completeness": "Are problem, method and results all covered?",
    "faithfulness": "Is everything actually in the paper (nothing invented)?",
    "clarity": "Is it easy for a student to understand?",
    "instructions": "Does it follow the requested length, format and headings?",
}

# Labels used to score answers.
QA_LABELS = {
    "": "(not scored)",
    "C": "Correct",
    "P": "Partly correct",
    "W": "Wrong",
    "H": "Hallucinated (answered a trap question)",
    "R": "Correctly refused (said not stated)",
}

SYSTEM_MESSAGE = "You are a helpful assistant that reads research papers."


def build_prompt(paper_text: str, instruction: str) -> str:
    """Put the paper in a clearly delimited block, then the instruction.

    This plays the role of 'uploading the PDF' in the chat window.
    """
    return (
        "Attached paper (full text):\n"
        "<<<PAPER\n"
        f"{paper_text}\n"
        "PAPER>>>\n\n"
        f"{instruction}"
    )
