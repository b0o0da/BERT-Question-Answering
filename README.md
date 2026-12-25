# 🔎 BERT Question Answering

Extractive question answering with **BERT**, fine-tuned on **SQuAD 2.0** (answerable questions) in TensorFlow, with a Streamlit demo app. Give it a passage and a question, and it finds the answer inside the passage.

> **Q:** Where does the Nile flow into?
> **Context:** The Nile is a major river in northeastern Africa. It flows north into the Mediterranean Sea.
> **A:** Mediterranean Sea

---

## 📈 Results

Evaluated on the 5,928 answerable questions of the official SQuAD 2.0 dev set:

| Metric | Score |
|---|---|
| Exact Match (EM) | **79.8%** |
| F1 | **87.6%** |

Unanswerable questions are excluded from both training and evaluation, so these numbers are **not comparable to the SQuAD 2.0 leaderboard**.

| Epoch | Train loss | Validation loss |
|---|---|---|
| 1 | 1.4940 | 0.9927 |
| 2 | 0.7517 | 0.9851 |

<img src="assets/loss_curve.png" alt="Training and validation loss over two epochs" width="420">

---

## 📂 Project Structure

```
BERT-Question-Answering/
├── bert-question-answering.ipynb   # training, evaluation and error analysis
├── app.py                          # Streamlit interface
├── qa.py                           # model loading and answer decoding
├── requirements.txt
├── assets/                         # figures from the notebook
└── bert_squad_tf/                  # fine-tuned weights (not in the repo, see below)
```

---

## 🚀 Run the App

```bash
python -m venv venv
source venv/bin/activate      # macOS/Linux
venv\Scripts\activate         # Windows

pip install -r requirements.txt
streamlit run app.py
```

It opens at [http://localhost:8501](http://localhost:8501).

### Add the fine-tuned weights

The weights are too large for GitHub. The last cell of the notebook saves them to a `bert_squad_tf` folder. The app looks for a model in this order:

1. The local `bert_squad_tf/` folder: copy the notebook's output next to `app.py`.
2. The Hugging Face Hub: `B0o0da/BERT-SQuAD-QA`, or any repo id set in the `QA_MODEL` environment variable.
3. The public `distilbert-base-cased-distilled-squad` model, so the demo still runs. The app shows a warning in this case, and the results above do not apply to it.

---

## 🏗️ How It Works

1. **Data:** keep the 86,821 answerable SQuAD 2.0 training questions.
2. **Tokenization:** encode question and context together, and map each answer from character positions to start and end tokens.
3. **Split:** 90/10 train/validation, grouped by context so no paragraph appears in both.
4. **Model:** `bert-base-uncased` with a QA head that outputs start and end logits.
5. **Decoding:** pick the best-scoring valid span (start ≤ end, at most 30 tokens).
6. **Evaluation:** EM and F1 against all reference answers, followed by error analysis.

| Hyperparameter | Value |
|---|---|
| Max sequence length | 384 |
| Batch size | 16 |
| Epochs | 2 |
| Optimizer | AdamW, weight decay 0.01 |
| Learning rate | 3e-5, 10% warmup then linear decay |
| Gradient clipping | Global norm 1.0 |
| Train / validation examples | 78,077 / 8,669 |

The app also reads passages longer than 384 tokens using overlapping windows. The notebook truncates them instead, which affects about 1% of the training examples.

### Reproduce the training

The notebook was run on Kaggle with the [SQuAD 2.0 dataset](https://www.kaggle.com/datasets/buildformacarov/squad-20). To run it elsewhere, update the two dataset paths.

---

## ⚠️ Limitations

- The model **always returns an answer**, even when the passage does not contain one.
- It is English only, and answers are copied from the passage rather than generated.
- The span score in the app is not a calibrated confidence.

## 🗺️ Roadmap

- [ ] Train on unanswerable questions and support "no answer"
- [ ] Use overlapping windows in training and evaluation

---

## 📄 License

This project is open for personal and educational use.
