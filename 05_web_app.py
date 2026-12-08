# streamlit run 05_web_app.py
import tempfile
from pathlib import Path

import streamlit as st

from llm import MODEL, client
from rag import ANSWER_PROMPT, Index, format_sources

st.set_page_config(page_title="Chat with your document")
st.title("Chat with your document")


@st.cache_resource(show_spinner="Reading and indexing the document ...")
def build_index(file_name, file_bytes):
    if file_bytes is None:
        return Index(file_name)
    # Index wants a path, so write the upload to a temp file
    suffix = Path(file_name).suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file_bytes)
    return Index(tmp.name)


with st.sidebar:
    uploaded = st.file_uploader("Upload a PDF or text file", type=["pdf", "txt", "md"])
    st.caption("No file? The sample report from the data folder is used.")

if uploaded:
    index = build_index(uploaded.name, uploaded.getvalue())
    doc_name = uploaded.name
else:
    index = build_index("data/sample_report.txt", None)
    doc_name = "sample_report.txt"
st.caption(f"Document: {doc_name} ({len(index.chunks)} chunks)")

# streamlit reruns the whole script on every interaction, history has to live here
if "history" not in st.session_state:
    st.session_state.history = []

for role, text in st.session_state.history:
    with st.chat_message(role):
        st.markdown(text)

question = st.chat_input("Ask a question about the document")
if question:
    st.session_state.history.append(("user", question))
    with st.chat_message("user"):
        st.markdown(question)

    hits = index.search(question, k=3)
    stream = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        stream=True,
        messages=[
            {"role": "system", "content": ANSWER_PROMPT},
            {"role": "user", "content": f"Sources:\n{format_sources(hits)}\n\nQuestion: {question}"},
        ],
    )
    with st.chat_message("assistant"):
        answer = st.write_stream(stream)
        with st.expander("Sources used for this answer"):
            for chunk_id, score, text in hits:
                st.markdown(f"**[{chunk_id}]** (similarity {score:.2f})")
                st.write(text)
    st.session_state.history.append(("assistant", answer))
