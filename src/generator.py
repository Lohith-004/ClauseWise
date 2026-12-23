
import re
import requests

from retriever import retrieve_relevant_chunks, retrieve_all_documents


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:3b"


def call_ollama(prompt):
    """
    Send a prompt to the locally running Ollama model.
    """
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False
        },
        timeout=180
    )

    response.raise_for_status()

    return response.json().get("response", "").strip()


def clean_summary(text):
    """
    Clean unnecessary Markdown escaping from generated summaries.
    """
    text = re.sub(r"\\([*_`~])", r"\1", text)

    text = (
        text.replace(r"\(", "(")
        .replace(r"\)", ")")
        .replace(r"\[", "[")
        .replace(r"\]", "]")
    )

    return text.strip()


def generate_answer(question):
    """
    Generate an answer using only the retrieved document chunks.
    Returns the answer and its source references.
    """
    results = retrieve_relevant_chunks(question)

    if not results:
        return (
            "I could not find relevant information in the uploaded documents.",
            []
        )

    context_parts = []
    sources = []

    for result in results:

        text = result.get("text", "")
        metadata = result.get("metadata", {}) or {}

        if text and text.strip():
            context_parts.append(text)

        source_info = {
            "source": metadata.get("source", "Unknown document"),
            "page": metadata.get("page", "Unknown")
        }

        if source_info not in sources:
            sources.append(source_info)

    if not context_parts:
        return (
            "I could not find relevant information in the uploaded documents.",
            []
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are ClauseWise, an AI document question-answering assistant.

Answer the user's question using ONLY the information provided
in the document context below.

STRICT RULES:
1. Do not use outside knowledge.
2. Do not invent facts or information.
3. If the answer is not available in the context, clearly say:
   "The requested information was not found in the uploaded documents."
4. Give a clear and direct answer.
5. Use bullet points when appropriate.
6. Do not mention information that is not supported by the context.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    answer = call_ollama(prompt)

    return answer, sources


def summarize_text(text, document_name):
    """
    Generate a summary for a given document text.
    """
    prompt = f"""
You are ClauseWise, an AI document summarization assistant.

Summarize the following content from the document:
{document_name}

STRICT RULES:
1. Use ONLY facts explicitly present in the provided content.
2. Do not invent facts, figures, names, or policies.
3. Preserve important dates, numbers, rules, and conditions.
4. Organize the summary using clear Markdown headings and bullet points.
5. Do not refer to documents or sections that are not provided.
6. If the content is unclear, do not guess.

DOCUMENT CONTENT:
{text}

SUMMARY:
"""

    summary = call_ollama(prompt)

    return clean_summary(summary)


def summarize_documents():
    """
    Generate individual summaries for all uploaded documents.

    Documents are processed in batches to avoid sending excessively
    large contexts to the LLM.

    Returns:
        {
            "overall_summary": str,
            "document_summaries": dict,
            "sources": list
        }
    """

    documents = retrieve_all_documents()

    if not documents:
        return {
            "overall_summary": "No documents have been uploaded yet.",
            "document_summaries": {},
            "sources": []
        }

    document_summaries = {}
    all_sources = []

    for document_key, chunks in documents.items():

        if not chunks:
            continue

        first_metadata = chunks[0].get("metadata", {}) or {}

        # Use metadata filename, falling back to dictionary key.
        document_name = (
            first_metadata.get("source")
            or document_key
            or "Unknown document"
        )

        document_id = first_metadata.get("document_id")

        print(f"Summarizing: {document_name}")

        batch_summaries = []
        document_sources = []

        # Process five chunks at a time.
        for index in range(0, len(chunks), 5):

            batch = chunks[index:index + 5]

            context = "\n\n".join(
                chunk["text"]
                for chunk in batch
                if chunk.get("text")
            )

            if not context.strip():
                continue

            batch_summary = summarize_text(
                context,
                document_name
            )

            if batch_summary:
                batch_summaries.append(batch_summary)

            # Collect source information for citations.
            for chunk in batch:

                metadata = chunk.get("metadata", {}) or {}

                source_info = {
                    "source": (
                        metadata.get("source")
                        or document_name
                    ),
                    "page": metadata.get("page", "Unknown")
                }

                if source_info not in document_sources:
                    document_sources.append(source_info)

        if not batch_summaries:
            continue

        # If there is only one batch, use its summary directly.
        if len(batch_summaries) == 1:

            final_summary = batch_summaries[0]

        else:

            # Combine batch summaries into one document summary.
            combined_context = "\n\n".join(batch_summaries)

            final_summary = summarize_text(
                combined_context,
                document_name
            )

        # Add a short document ID suffix when available so that
        # documents with identical filenames remain distinguishable.
        summary_key = (
            f"{document_name} [{document_id[:8]}]"
            if document_id
            else document_name
        )

        document_summaries[summary_key] = final_summary

        all_sources.extend(document_sources)

    # Remove duplicate source-page references.
    unique_sources = []
    seen_sources = set()

    for source in all_sources:

        source_key = (
            source["source"],
            source["page"]
        )

        if source_key not in seen_sources:

            seen_sources.add(source_key)
            unique_sources.append(source)

    # Build the overall summary deterministically.
    # This avoids asking the LLM to invent an overview of documents.
    overall_lines = [
        "### Document Overview",
        "",
        (
            f"ClauseWise successfully processed "
            f"**{len(document_summaries)} document(s)**."
        ),
        "",
        "### Uploaded Documents",
        ""
    ]

    for document_name in document_summaries:

        overall_lines.append(
            f"- **{document_name}** — "
            f"An individual summary is available below."
        )

    overall_summary = "\n".join(overall_lines)

    return {
        "overall_summary": overall_summary,
        "document_summaries": document_summaries,
        "sources": unique_sources
    }


def main():
    """
    Run ClauseWise in terminal mode for basic question answering.
    """

    print("\n===== ClauseWise AI =====")
    print("Ask questions about your uploaded documents.")
    print("Type 'exit' to quit.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        if not question:
            continue

        try:

            answer, sources = generate_answer(question)

            print("\nClauseWise:", answer)

            if sources:

                print("\nSources:")

                for source in sources:

                    print(
                        f"- {source['source']} "
                        f"(Page {source['page']})"
                    )

            print()

        except requests.RequestException as error:

            print("\nOllama connection error:", error)

        except Exception as error:

            print("\nAn unexpected error occurred:", error)


if __name__ == "__main__":
    main()
