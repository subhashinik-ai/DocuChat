"""RAG pipeline for DocuChat.

Responsibilities:
  1. Load uploaded PDF files and split them into overlapping text chunks.
  2. Embed the chunks and index them in an in-memory FAISS vector store.
  3. Answer questions by retrieving the most relevant chunks and passing
     them to the LLM with a grounded prompt, returning source citations.
"""

import os
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

SYSTEM_PROMPT = """You are DocuChat, a helpful assistant that answers questions
STRICTLY using the provided document context.

Rules:
- Answer only from the context below. Do not use outside knowledge.
- If the answer is not in the context, say: "I could not find that in the uploaded documents."
- Be concise and factual. Quote short phrases from the context when helpful.

Context:
{context}"""


def load_and_chunk_pdfs(uploaded_files) -> list[Document]:
    """Convert Streamlit UploadedFile objects into chunked LangChain Documents."""
    documents: list[Document] = []

    for uploaded_file in uploaded_files:
        # PyPDFLoader needs a file path, so write the upload to a temp file.
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        try:
            pages = PyPDFLoader(tmp_path).load()
            for page in pages:
                # Keep the original filename (not the temp path) for citations.
                page.metadata["source"] = uploaded_file.name
            documents.extend(pages)
        finally:
            os.unlink(tmp_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def build_vector_store(chunks: list[Document], api_key: str) -> FAISS:
    """Embed chunks and build an in-memory FAISS index."""
    embeddings = OpenAIEmbeddings(model=config.EMBEDDING_MODEL, api_key=api_key)
    return FAISS.from_documents(chunks, embeddings)


def answer_question(question: str, vector_store: FAISS, api_key: str) -> dict:
    """Retrieve relevant chunks and generate a grounded answer.

    Returns a dict: {"answer": str, "sources": [{"source", "page", "snippet"}]}
    """
    retriever = vector_store.as_retriever(search_kwargs={"k": config.TOP_K})
    retrieved_docs = retriever.invoke(question)

    context = "\n\n---\n\n".join(
        f"[{doc.metadata.get('source', 'unknown')} — page {doc.metadata.get('page', 0) + 1}]\n"
        f"{doc.page_content}"
        for doc in retrieved_docs
    )

    llm = ChatOpenAI(
        model=config.CHAT_MODEL,
        temperature=config.TEMPERATURE,
        api_key=api_key,
    )
    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", "{question}")]
    )
    chain = prompt | llm
    response = chain.invoke({"context": context, "question": question})

    sources = [
        {
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page", 0) + 1,
            "snippet": doc.page_content[:300].strip(),
        }
        for doc in retrieved_docs
    ]

    return {"answer": response.content, "sources": sources}
