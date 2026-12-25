"""BERT Question Answering - Streamlit demo app."""

import html

import streamlit as st

import qa

EXAMPLES = {
    "The Nile": (
        "Where does the Nile flow into?",
        "The Nile is a major river in northeastern Africa. It flows north into the "
        "Mediterranean Sea. It is about 6,650 km long, and its drainage basin covers "
        "eleven countries, including Egypt, Sudan and Ethiopia.",
    ),
    "BERT": (
        "Who developed BERT?",
        "BERT is a language model introduced in October 2018 by researchers at Google. "
        "It learns to represent text as a sequence of vectors using self-supervised "
        "learning, and it uses the encoder-only transformer architecture.",
    ),
    "Great Pyramid": (
        "How long did it take to build the pyramid?",
        "The Great Pyramid of Giza is the largest Egyptian pyramid. It served as the tomb "
        "of pharaoh Khufu, who ruled during the Fourth Dynasty. It was built over a period "
        "of about 26 years and is the oldest of the Seven Wonders of the Ancient World.",
    ),
}

st.set_page_config(page_title="BERT Question Answering", page_icon="🔎", layout="centered")


@st.cache_resource(show_spinner="Loading the QA model...")
def get_model():
    return qa.load_model()


def use_example(name):
    st.session_state["question"], st.session_state["context"] = EXAMPLES[name]


st.title("🔎 BERT Question Answering")
st.write("Paste a passage, ask a question about it, and the model highlights the answer in the text.")

tokenizer, model, model_name, is_finetuned = get_model()
if is_finetuned:
    st.caption(f"Model: fine-tuned BERT · `{model_name}`")
else:
    st.warning(
        f"The fine-tuned BERT weights were not found, so this demo is using the public model "
        f"`{model_name}`. See the README to add the weights."
    )

st.caption("Try an example:")
for col, name in zip(st.columns(len(EXAMPLES)), EXAMPLES):
    col.button(name, on_click=use_example, args=(name,))

with st.form("qa"):
    context = st.text_area("Context", key="context", height=220, placeholder="Paste an English passage...")
    question = st.text_input("Question", key="question", placeholder="Ask something the passage answers...")
    submitted = st.form_submit_button("Find the answer", type="primary")

if submitted:
    if not context.strip() or not question.strip():
        st.warning("Please enter both a context and a question.")
    else:
        try:
            with st.spinner("Reading..."):
                result = qa.answer(question, context, tokenizer, model)
        except ValueError as e:
            st.error(str(e))
        else:
            st.subheader("Answer")
            st.html(f"<div style='font-size:1.4rem; font-weight:600'>{html.escape(result.text)}</div>")
            before, after = context[: result.start], context[result.end :]
            st.html(
                "<div style='white-space:pre-wrap; line-height:1.7'>"
                f"{html.escape(before)}"
                "<mark style='background:#ffe08a; color:#222; padding:1px 4px; border-radius:4px'>"
                f"{html.escape(result.text)}</mark>"
                f"{html.escape(after)}</div>"
            )
            st.caption(f"Span score: {result.score:.0%} · Windows read: {result.windows}")

st.divider()
st.caption(
    "The model was trained on answerable questions only, so it always returns a span, "
    "even when the passage does not contain the answer."
)
