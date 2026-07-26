"""Streamlit app for asking questions about a PDF."""

import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from local_llm import AiModel
from local_embedding import LocalEmbedding
from pdf_reader import PdfReader


# ------------------------------------------------------------------
# Page configuration  (must be the very first Streamlit call)
# ------------------------------------------------------------------

st.set_page_config(
    page_title="RAG Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------------------------------------------
# Session state
# ------------------------------------------------------------------

for key, default in [
    ("file_name", None),
    ("temp_path", None),
    ("embedding", None),
    ("history", []),
    ("paragraph_count", 0),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# Cached helpers

@st.cache_resource(show_spinner=False)
def load_model() -> AiModel:
    '''
        Load the model once and reuse it on reruns.
    '''
    load_dotenv()
    return AiModel()


def save_pdf(file) -> str:
    '''
        Save the uploaded PDF to a temporary file and return its path.
    '''
    suffix = f"_{file.name}"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file.getvalue())
        return tmp.name


# Sidebar

with st.sidebar:
    st.markdown("## 📄 RAG Assistant")
    st.markdown("Ask questions about any PDF — fully local, no cloud required.")
    st.divider()

    st.markdown("#### Model")
    with st.status("Loading LLM — this may take a minute on first run…", expanded=True) as model_status:
        model = load_model()
        model_status.update(label="LLM ready", state="complete", expanded=False)

    st.divider()

    st.markdown("#### Document")
    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        help="Drag and drop a PDF here, or click Browse files.",
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        if uploaded_file.name != st.session_state.file_name:
            if st.session_state.temp_path and os.path.exists(st.session_state.temp_path):
                os.unlink(st.session_state.temp_path)

            st.session_state.file_name = uploaded_file.name
            st.session_state.temp_path = save_pdf(uploaded_file)
            st.session_state.embedding = None
            st.session_state.history = []
            st.session_state.paragraph_count = 0

        if st.session_state.embedding is None:
            with st.status("Processing document…", expanded=True) as doc_status:
                st.write("Extracting text from PDF…")
                reader = PdfReader(st.session_state.temp_path)
                paragraphs = reader.get_paragraphs()
                st.session_state.paragraph_count = len(paragraphs)

                st.write(f"Building embedding index for {len(paragraphs)} paragraphs…")
                index = LocalEmbedding()
                index.build_index(paragraphs)
                st.session_state.embedding = index

                doc_status.update(
                    label=f"Document ready — {len(paragraphs)} paragraphs indexed",
                    state="complete",
                    expanded=False,
                )
        else:
            st.success(
                f"{st.session_state.file_name}\n\n"
                f"{st.session_state.paragraph_count} paragraphs indexed"
            )
    else:
        st.info("Upload a PDF to get started.")

    st.divider()
    st.caption("Powered by **Qwen2.5-3B-Instruct** + **MiniLM-L6-v2** · runs entirely on your machine")


# Main area

st.markdown("# Ask Your Document")

if st.session_state.embedding is None:
    st.markdown("> **Upload a PDF in the sidebar** to begin asking questions.")
else:
    st.markdown(
        f"Chatting about **{st.session_state.file_name}** · "
        f"{st.session_state.paragraph_count} paragraphs indexed"
    )

st.divider()

for message in st.session_state.history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input(
    placeholder="Ask a question about your document…",
    disabled=(st.session_state.embedding is None),
)

if prompt:
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        answer_stream = model.ask_a_question_from_pdf_stream(
            pdf_path=st.session_state.temp_path,
            prompt=prompt,
            local_embedding=st.session_state.embedding,
        )
        answer = st.write_stream(answer_stream)

    st.session_state.history.append({"role": "assistant", "content": answer})


# Run with: streamlit run main.py