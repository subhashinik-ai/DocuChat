"""DocuChat — RAG-based Document Q&A Assistant (Streamlit frontend).

Run with:  streamlit run app.py
"""

import streamlit as st

import config
import rag_pipeline

st.set_page_config(page_title="DocuChat", page_icon="📄", layout="wide")


# ---------------------------------------------------------------- session state
if "messages" not in st.session_state:
    st.session_state.messages = []          # chat history: [{"role", "content", "sources"}]
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []


# ---------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("📄 DocuChat")
    st.caption("Ask questions answered strictly from your PDF documents.")

    # API key: prefer the environment (.env), allow a manual override for demos.
    env_key = config.get_openai_api_key()
    if env_key:
        st.success("OpenAI API key loaded from environment ✅")
        api_key = env_key
    else:
        st.warning("OPENAI_API_KEY not found in environment / .env file.")
        api_key = st.text_input(
            "Enter your OpenAI API key",
            type="password",
            help="Set OPENAI_API_KEY in a .env file to skip this step.",
        ).strip()

    st.divider()

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )

    process_clicked = st.button(
        "Process documents",
        type="primary",
        use_container_width=True,
        disabled=not uploaded_files,
    )

    if process_clicked:
        if not api_key:
            st.error("Please provide an OpenAI API key first.")
        else:
            with st.spinner("Chunking, embedding and indexing…"):
                try:
                    chunks = rag_pipeline.load_and_chunk_pdfs(uploaded_files)
                    if not chunks:
                        st.error("No readable text found in the uploaded PDFs.")
                    else:
                        st.session_state.vector_store = rag_pipeline.build_vector_store(
                            chunks, api_key
                        )
                        st.session_state.indexed_files = [f.name for f in uploaded_files]
                        st.session_state.messages = []
                        st.success(
                            f"Indexed {len(chunks)} chunks from "
                            f"{len(uploaded_files)} file(s)."
                        )
                except Exception as exc:
                    st.error(f"Failed to process documents: {exc}")

    if st.session_state.indexed_files:
        st.divider()
        st.subheader("Indexed documents")
        for name in st.session_state.indexed_files:
            st.markdown(f"- {name}")
        if st.button("Clear session", use_container_width=True):
            st.session_state.vector_store = None
            st.session_state.indexed_files = []
            st.session_state.messages = []
            st.rerun()


# ------------------------------------------------------------------- main panel
st.header("Chat with your documents")

if st.session_state.vector_store is None:
    st.info("👈 Upload one or more PDFs in the sidebar and click **Process documents** to begin.")

# Replay chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("📚 Sources"):
                for src in message["sources"]:
                    st.markdown(f"**{src['source']} — page {src['page']}**")
                    st.caption(src["snippet"] + "…")

# Chat input
question = st.chat_input(
    "Ask a question about your documents…",
    disabled=st.session_state.vector_store is None,
)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                result = rag_pipeline.answer_question(
                    question, st.session_state.vector_store, api_key
                )
            except Exception as exc:
                st.error(f"Failed to generate an answer: {exc}")
            else:
                st.markdown(result["answer"])
                if result["sources"]:
                    with st.expander("📚 Sources"):
                        for src in result["sources"]:
                            st.markdown(f"**{src['source']} — page {src['page']}**")
                            st.caption(src["snippet"] + "…")
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"],
                    }
                )
