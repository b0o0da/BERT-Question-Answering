"""Extractive question answering: model loading and answer-span decoding."""

import os

# Must be set before TensorFlow / Transformers are imported (same as training).
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer, TFAutoModelForQuestionAnswering

LOCAL_MODEL = Path(__file__).parent / "bert_squad_tf"
HUB_MODEL = os.environ.get("QA_MODEL", "B0o0da/BERT-SQuAD-QA")
FALLBACK_MODEL = "distilbert-base-cased-distilled-squad"

MAX_LEN = 384            # same as training
STRIDE = 128             # overlap between windows when the context is long
MAX_ANSWER_LEN = 30      # tokens
MAX_QUESTION_TOKENS = 128
BATCH = 8


@dataclass
class Answer:
    text: str
    start: int           # character offsets in the context
    end: int
    score: float         # softmax probability of the span, not calibrated
    windows: int


def load_model():
    """Return (tokenizer, model, name, is_finetuned).

    Tries the local folder, then the Hugging Face Hub, then a public SQuAD model.
    """
    sources = [(HUB_MODEL, True), (FALLBACK_MODEL, False)]
    if (LOCAL_MODEL / "config.json").exists():
        sources.insert(0, (str(LOCAL_MODEL), True))

    errors = []
    for name, is_finetuned in sources:
        try:
            tokenizer = AutoTokenizer.from_pretrained(name)
            model = TFAutoModelForQuestionAnswering.from_pretrained(name, use_safetensors=False)
            return tokenizer, model, Path(name).name if is_finetuned else name, is_finetuned
        except Exception as e:
            errors.append(f"{name}: {e}")
    raise RuntimeError("Could not load any QA model.\n" + "\n".join(errors))


def _softmax(x):
    x = np.exp(x - x.max())
    return x / x.sum()


def best_span(start_logits, end_logits):
    """Best (start, end) pair with start <= end and at most MAX_ANSWER_LEN tokens."""
    n = len(start_logits)
    scores = start_logits[:, None] + end_logits[None, :]
    allowed = np.triu(np.ones((n, n), dtype=bool)) & ~np.triu(
        np.ones((n, n), dtype=bool), k=MAX_ANSWER_LEN
    )
    scores = np.where(allowed, scores, -np.inf)
    i, j = np.unravel_index(scores.argmax(), scores.shape)
    return i, j, scores[i, j]


def answer(question, context, tokenizer, model):
    """Extract the answer to `question` from `context`, using overlapping windows."""
    question, has_text = question.strip(), bool(context.strip())
    if not question or not has_text:
        raise ValueError("Both a question and a context are required.")
    if len(tokenizer.tokenize(question)) > MAX_QUESTION_TOKENS:
        raise ValueError(f"The question is too long (max {MAX_QUESTION_TOKENS} tokens).")

    enc = tokenizer(
        question,
        context,
        truncation="only_second",
        max_length=MAX_LEN,
        stride=STRIDE,
        padding="max_length",
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        return_tensors="np",
    )
    n_windows = len(enc["input_ids"])

    s_logits, e_logits = [], []
    for i in range(0, n_windows, BATCH):
        batch = {k: enc[k][i : i + BATCH] for k in tokenizer.model_input_names}
        out = model(batch, training=False)
        s_logits.append(out.start_logits.numpy())
        e_logits.append(out.end_logits.numpy())
    s_logits, e_logits = np.concatenate(s_logits), np.concatenate(e_logits)

    # Only context tokens may be part of an answer.
    mask = np.array([[sid == 1 for sid in enc.sequence_ids(w)] for w in range(n_windows)])
    if not mask.any():
        raise ValueError("The context has no readable text.")
    p_start = np.zeros(mask.shape)
    p_end = np.zeros(mask.shape)
    p_start[mask] = _softmax(s_logits[mask])
    p_end[mask] = _softmax(e_logits[mask])

    best = None
    for w in range(n_windows):
        ctx = np.flatnonzero(mask[w])
        if len(ctx) == 0:
            continue
        i, j, score = best_span(s_logits[w][ctx], e_logits[w][ctx])
        if best is None or score > best[0]:
            best = (score, w, ctx[i], ctx[j])

    _, w, s_tok, e_tok = best
    start = int(enc["offset_mapping"][w][s_tok][0])
    end = int(enc["offset_mapping"][w][e_tok][1])
    return Answer(
        text=context[start:end],
        start=start,
        end=end,
        score=float(p_start[w, s_tok] * p_end[w, e_tok]),
        windows=n_windows,
    )
