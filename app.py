
import hashlib
import streamlit as st
import sys
from pathlib import Path

# Set project paths before importing local modules
PROJECT_DIR = Path(__file__).resolve().parent
SRC_DIR = PROJECT_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

# Import modules from src
from generator import generate_answer, summarize_documents
from ingest import ingest_pdf
from vector_store import get_documents, delete_document


st.set_page_config(
    page_title="ClauseWise AI",
    page_icon="📄",
    layout="wide"
)


# ---------------- PAGE HEADER ----------------

st.title("📄 ClauseWise")
st.subheader("AI-Powered Document Intelligence Assistant")

st.write(
    "Upload your PDF documents and ask questions. "
    "ClauseWise finds answers directly from your documents."
)

st.divider()


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.header("📁 Document Management")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Process Documents", use_container_width=True):

        if not uploaded_files:
            st.warning("Please upload at least one PDF.")

        else:

            upload_dir = PROJECT_DIR / "data" / "uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)

            progress = st.progress(0)

            for index, uploaded_file in enumerate(uploaded_files):

                try:
                    file_bytes = uploaded_file.getvalue()

                    # Generate content-based document ID
                    document_id = hashlib.sha256(
                        file_bytes
                    ).hexdigest()

                    # Use hash as physical filename
                    file_path = upload_dir / f"{document_id}.pdf"

                    # Save only if not already present
                    if not file_path.exists():
                        file_path.write_bytes(file_bytes)

                    # Preserve original filename in ChromaDB
                    result = ingest_pdf(
                        file_path,
                        source_name=uploaded_file.name
                    )

                    st.success(
                        f"Processed: {result['filename']} "
                        f"({result['chunks']} chunks)"
                    )

                except Exception as error:

                    st.error(
                        f"Failed: {uploaded_file.name} - {error}"
                    )

                progress.progress(
                    (index + 1) / len(uploaded_files)
                )

            st.rerun()

    st.divider()

    # ---------------- STORED DOCUMENTS ----------------

    st.header("📚 Stored Documents")

    documents = get_documents()

    if documents:

        for document in documents:

            document_id = document["document_id"]
            source = document["source"]

            # Unique widget key for each document
            unique_key = document_id or f"legacy_{source}"

            col1, col2 = st.columns([3, 1])

            with col1:
                st.write(f"📄 {source}")

            with col2:

                if st.button(
                    "🗑️",
                    key=f"delete_{unique_key}"
                ):

                    delete_document(
                        source,
                        document_id=document_id
                    )

                    st.success(f"{source} deleted!")

                    st.rerun()

    else:

        st.info("No documents stored yet.")

    st.caption(
        "Powered by Ollama, ChromaDB and Streamlit"
    )


# ---------------- DOCUMENT SUMMARIZATION ----------------

st.divider()

st.header("📝 Document Summarization")

if st.button(
    "Summarize All Documents",
    use_container_width=True
):

    with st.spinner("Analyzing and summarizing documents..."):

        try:

            summary_result = summarize_documents()

            st.session_state.summary_result = summary_result

            st.success("Document summarization completed!")

        except Exception as error:

            st.error(f"Summarization failed: {error}")


# ---------------- DOCUMENT SUMMARIES ----------------

if "summary_result" in st.session_state:

    summary_result = st.session_state.summary_result

    st.header("📝 Document Summaries")

    st.subheader("📚 Overall Summary")

    st.markdown(summary_result["overall_summary"])

    st.divider()

    st.subheader("📄 Individual Document Summaries")

    for document_name, summary in summary_result["document_summaries"].items():

        with st.expander(document_name):

            st.markdown(summary)

    with st.expander("📌 Summary Sources"):

        for source in summary_result["sources"]:

            st.write(
                f"📄 {source['source']} | Page {source['page']}"
            )

    st.divider()


# ---------------- CHAT HISTORY ----------------

if "messages" not in st.session_state:

    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("📚 View Sources"):

                for source in message["sources"]:

                    st.write(
                        f"📄 {source['source']} | "
                        f"Page {source['page']}"
                    )


# ---------------- CHAT INPUT ----------------

question = st.chat_input(
    "Ask something about your documents..."
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching documents and generating answer..."
        ):

            try:

                answer, sources = generate_answer(question)

                st.markdown(answer)

                if sources:

                    with st.expander("📚 View Sources"):

                        for source in sources:

                            st.write(
                                f"📄 {source['source']} | "
                                f"Page {source['page']}"
                            )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as error:

                st.error(
                    f"Something went wrong: {error}"
                )
