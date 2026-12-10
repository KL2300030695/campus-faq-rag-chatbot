"""Streamlit entry point for the campus FAQ chatbot."""

import logging
import os
from pathlib import Path

import streamlit as st

from rag import DATASET_PATH, MAX_QUESTION_LENGTH, LocalLLM, Reply, Retriever, answer_question, load_records

st.set_page_config(page_title="Northfield Campus FAQ", page_icon="🎓")

logger = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def get_retriever(path: Path, modified_ns: int) -> Retriever:
    return Retriever(load_records(path))


@st.cache_resource(show_spinner=False)
def get_model() -> LocalLLM:
    return LocalLLM()


def show_reply(reply: Reply) -> None:
    with st.chat_message("assistant"):
        st.text(reply.text)
        if reply.source:
            source = reply.source
            with st.expander(f"Source · {source.record.id} · {source.record.topic}"):
                st.text(source.record.question)
                st.text(source.record.answer)
                st.caption(f"Cosine similarity · {source.score:.2f}")


dataset = Path(os.getenv("RAG_DATASET_PATH", str(DATASET_PATH)))
history = st.session_state.setdefault("messages", [])

with st.sidebar:
    st.subheader("Dataset")
    st.text(dataset.name)
    if dataset == DATASET_PATH:
        st.caption("Original sample FAQs for a fictional college.")
    st.divider()
    st.subheader("Try a question")
    example = None
    for prompt in (
        "When does the campus library open?",
        "I forgot my portal password. What should I do?",
        "What is the annual tuition fee?",
    ):
        if st.button(prompt, width="stretch"):
            example = prompt
    st.divider()
    if st.button("Clear chat", width="stretch"):
        history.clear()
        st.rerun()

st.title("Campus FAQ")
st.caption("Ask about campus services and see the dataset row behind each answer.")

for question, reply in history:
    with st.chat_message("user"):
        st.text(question)
    show_reply(reply)

typed = st.chat_input("Ask about the campus dataset", max_chars=MAX_QUESTION_LENGTH)
question = (typed or example or "").strip()
if question:
    with st.chat_message("user"):
        st.text(question)
    try:
        with st.spinner("Looking up campus records…"):
            retriever = get_retriever(dataset, dataset.stat().st_mtime_ns)
            reply = answer_question(question, retriever.search, lambda context: get_model()(context))
    except Exception:
        logger.exception("Could not complete the request")
        st.error("The dataset or models could not be loaded. Check the setup instructions and the terminal error, then retry.")
    else:
        history.append((question, reply))
        show_reply(reply)
