
import re
import sys
import unicodedata
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
SRC_DIR = PROJECT_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

from retriever import retrieve_relevant_chunks
from generator import generate_answer, NOT_FOUND_MESSAGE


# ---------------- EVALUATION DATASET ----------------

EVALUATION_DATASET = [
    {
        "question": "How much notice is required before leaving the company?",
        "expected_source": "sample.pdf",
        "expected_page": 1,
        "answerable": True,
        "expected_keywords": ["90 days"],
        "expected_evidence": ["90 days", "HR portal"]
    },
    {
        "question": "How many paid leaves do employees receive per year?",
        "expected_source": "sample.pdf",
        "expected_page": 1,
        "answerable": True,
        "expected_keywords": ["18", "paid leaves"],
        "expected_evidence": ["18 paid leaves", "calendar year"]
    },
    {
        "question": "What company assets must employees return?",
        "expected_source": "sample.pdf",
        "expected_page": 1,
        "answerable": True,
        "expected_keywords": ["laptops", "access cards"],
        "expected_evidence": [
            "laptops",
            "access cards",
            "final working day"
        ]
    },
    {
        "question": "What are the standard working hours?",
        "expected_source": "sample.pdf",
        "expected_page": 1,
        "answerable": True,
        "expected_keywords": ["9 AM", "6 PM"],
        "expected_evidence": [
            "9 AM to 6 PM",
            "Monday through Friday"
        ]
    },
    {
        "question": "How much salary does the company provide?",
        "expected_source": None,
        "expected_page": None,
        "answerable": False,
        "expected_keywords": [],
        "expected_evidence": []
    },
    {
        "question": "Does the company provide health insurance?",
        "expected_source": None,
        "expected_page": None,
        "answerable": False,
        "expected_keywords": [],
        "expected_evidence": []
    }
]

TOP_K = 3


# ---------------- TEXT NORMALIZATION ----------------

def normalize_text(text):
    """
    Normalize Unicode, punctuation and simple plural variations.

    Examples:
        ﬁnal -> final
        90-day -> 90 day
        90 days -> 90 day
        laptops -> laptop
    """

    # Normalize Unicode ligatures and compatibility characters.
    text = unicodedata.normalize("NFKC", text)

    text = text.lower()

    # Normalize punctuation and hyphens.
    text = re.sub(r"[^a-z0-9]+", " ", text)

    words = text.split()

    normalized_words = []

    for word in words:

        # Handle simple plural variations.
        if word.endswith("s") and len(word) > 3:
            word = word[:-1]

        normalized_words.append(word)

    return " ".join(normalized_words)


# ---------------- QUESTION EVALUATION ----------------

def evaluate_question(test_case):

    question = test_case["question"]
    expected_source = test_case["expected_source"]
    expected_page = test_case["expected_page"]
    answerable = test_case["answerable"]

    # ---------------- RETRIEVAL ----------------

    results = retrieve_relevant_chunks(
        question,
        top_k=TOP_K
    )

    retrieved_sources = [
        result.get("metadata", {}).get("source", "")
        for result in results
    ]

    relevant_results = [
        result for result in results
        if expected_source
        and result.get("metadata", {}).get("source") == expected_source
    ]

    distances = [
        result["distance"]
        for result in results
        if result.get("distance") is not None
    ]

    average_distance = (
        sum(distances) / len(distances)
        if distances else None
    )

    if answerable:

        retrieval_hit = len(relevant_results) > 0

        precision = (
            len(relevant_results) / len(results)
            if results else 0.0
        )

        retrieval_passed = retrieval_hit

    else:

        retrieval_hit = False

        precision = (
            1.0 if not results else 0.0
        )

        retrieval_passed = len(results) == 0

    # ---------------- EVIDENCE VALIDATION ----------------

    retrieved_context = normalize_text(
        " ".join(
            result.get("text", "")
            for result in results
        )
    )

    expected_evidence = test_case["expected_evidence"]

    matched_evidence = [
        evidence
        for evidence in expected_evidence
        if normalize_text(evidence) in retrieved_context
    ]

    evidence_coverage = (
        len(matched_evidence) / len(expected_evidence)
        if expected_evidence else 1.0
    )

    evidence_passed = (
        len(matched_evidence) == len(expected_evidence)
    )

    # ---------------- GENERATION ----------------

    answer, sources = generate_answer(question)

    normalized_answer = normalize_text(answer)

    if answerable:

        expected_keywords = test_case["expected_keywords"]

        matched_keywords = []

        for keyword in expected_keywords:

            normalized_keyword = normalize_text(keyword)

            if normalized_keyword in normalized_answer:
                matched_keywords.append(keyword)

        answer_correct = (
            len(matched_keywords) == len(expected_keywords)
        )

        not_found = (
            answer.strip() == NOT_FOUND_MESSAGE
        )

    else:

        matched_keywords = []

        not_found = (
            answer.strip() == NOT_FOUND_MESSAGE
        )

        answer_correct = not_found

    # ---------------- CITATION VALIDATION ----------------

    valid_citations = []

    for source in sources:

        if (
            source.get("source") == expected_source
            and source.get("page") == expected_page
        ):
            valid_citations.append(source)

    if answerable:

        citation_correct = len(valid_citations) > 0

    else:

        citation_correct = len(sources) == 0

    # ---------------- FINAL RESULT ----------------

    if answerable:

        end_to_end_passed = (
            retrieval_passed
            and answer_correct
            and evidence_passed
            and citation_correct
        )

    else:

        end_to_end_passed = (
            retrieval_passed
            and not_found
            and citation_correct
        )

    return {
        "question": question,
        "results": results,
        "retrieved_sources": retrieved_sources,
        "sources": sources,
        "answer": answer,
        "retrieval_hit": retrieval_hit,
        "precision": precision,
        "average_distance": average_distance,
        "retrieval_passed": retrieval_passed,
        "matched_keywords": matched_keywords,
        "answer_correct": answer_correct,
        "matched_evidence": matched_evidence,
        "evidence_coverage": evidence_coverage,
        "evidence_passed": evidence_passed,
        "citation_correct": citation_correct,
        "not_found": not_found,
        "end_to_end_passed": end_to_end_passed,
        "answerable": answerable
    }


# ---------------- MAIN EVALUATION ----------------

def main():

    print(
        "\n========== CLAUSEWISE EVIDENCE-BASED RAG EVALUATION ==========\n"
    )

    evaluations = []

    for index, test_case in enumerate(
        EVALUATION_DATASET,
        start=1
    ):

        print(f"\nTEST CASE {index}")
        print("=" * 70)

        try:

            evaluation = evaluate_question(test_case)

        except Exception as error:

            print("Evaluation error:", error)

            evaluations.append({
                "question": test_case["question"],
                "answerable": test_case["answerable"],
                "retrieval_passed": False,
                "answer_correct": False,
                "evidence_passed": False,
                "evidence_coverage": 0.0,
                "citation_correct": False,
                "end_to_end_passed": False,
                "retrieval_hit": False,
                "precision": 0.0,
                "average_distance": None,
                "results": [],
                "answer": "Evaluation failed.",
                "sources": [],
                "matched_keywords": [],
                "matched_evidence": [],
                "not_found": False
            })

            continue

        evaluations.append(evaluation)

        print("Question:", evaluation["question"])

        # ---------------- RETRIEVED DOCUMENTS ----------------

        print("\nRetrieved documents:")

        if not evaluation["results"]:

            print("No relevant chunks retrieved.")

        for rank, result in enumerate(
            evaluation["results"],
            start=1
        ):

            metadata = result.get("metadata", {})

            print(f"\nResult {rank}")
            print("Source:", metadata.get("source"))
            print("Page:", metadata.get("page"))
            print("Distance:", result.get("distance"))

            print(
                "Content:",
                result.get("text", "")[:200],
                "..."
            )

        # ---------------- GENERATED ANSWER ----------------

        print("\nGenerated answer:")
        print(evaluation["answer"])

        # ---------------- CITATIONS ----------------

        print("\nCitation references:")
        print(evaluation["sources"])

        # ---------------- METRICS ----------------

        print(
            "\nRetrieval passed:",
            evaluation["retrieval_passed"]
        )

        print(
            "Matched keywords:",
            evaluation["matched_keywords"]
        )

        print(
            "Answer correct:",
            evaluation["answer_correct"]
        )

        print(
            "Matched evidence:",
            evaluation["matched_evidence"]
        )

        # ---------------- DEBUG OUTPUT ----------------

        print("\nDEBUG: FULL RETRIEVED CHUNK TEXT")

        for chunk in evaluation["results"]:

            print(chunk.get("text", ""))

        # ---------------- EVIDENCE RESULTS ----------------

        print(
            "\nEvidence coverage:",
            f"{evaluation['evidence_coverage']:.2%}"
        )

        print(
            "Evidence passed:",
            evaluation["evidence_passed"]
        )

        print(
            "Citation correct:",
            evaluation["citation_correct"]
        )

        print(
            "Not-found response:",
            evaluation["not_found"]
        )

        print(
            "End-to-end status:",
            "PASS" if evaluation["end_to_end_passed"] else "FAIL"
        )

    # ---------------- AGGREGATE METRICS ----------------

    total = len(evaluations)

    passed = sum(
        item["end_to_end_passed"]
        for item in evaluations
    )

    answerable_tests = [
        item for item in evaluations
        if item["answerable"]
    ]

    unanswerable_tests = [
        item for item in evaluations
        if not item["answerable"]
    ]

    retrieval_hit_rate = (
        sum(item["retrieval_hit"] for item in answerable_tests)
        / len(answerable_tests)
        if answerable_tests else 0.0
    )

    average_precision = (
        sum(item["precision"] for item in answerable_tests)
        / len(answerable_tests)
        if answerable_tests else 0.0
    )

    answer_accuracy = (
        sum(item["answer_correct"] for item in answerable_tests)
        / len(answerable_tests)
        if answerable_tests else 0.0
    )

    evidence_accuracy = (
        sum(item["evidence_passed"] for item in answerable_tests)
        / len(answerable_tests)
        if answerable_tests else 0.0
    )

    average_evidence_coverage = (
        sum(item["evidence_coverage"] for item in answerable_tests)
        / len(answerable_tests)
        if answerable_tests else 0.0
    )

    citation_accuracy = (
        sum(item["citation_correct"] for item in evaluations)
        / total
        if total else 0.0
    )

    no_answer_accuracy = (
        sum(item["not_found"] for item in unanswerable_tests)
        / len(unanswerable_tests)
        if unanswerable_tests else 0.0
    )

    overall_accuracy = (
        passed / total
        if total else 0.0
    )

    all_distances = [
        result["distance"]
        for item in evaluations
        for result in item["results"]
        if result.get("distance") is not None
    ]

    overall_average_distance = (
        sum(all_distances) / len(all_distances)
        if all_distances else None
    )

    # ---------------- FINAL REPORT ----------------

    print("\n\n========== FINAL EVALUATION SUMMARY ==========")

    print(f"\nTotal test cases: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")

    print("\nRETRIEVAL METRICS")

    print(
        f"Hit Rate@{TOP_K}:",
        f"{retrieval_hit_rate:.2%}"
    )

    print(
        f"Average Precision@{TOP_K}:",
        f"{average_precision:.2%}"
    )

    print("\nGENERATION METRICS")

    print(
        "Answer accuracy:",
        f"{answer_accuracy:.2%}"
    )

    print(
        "No-answer accuracy:",
        f"{no_answer_accuracy:.2%}"
    )

    print("\nEVIDENCE AND CITATION METRICS")

    print(
        "Evidence accuracy:",
        f"{evidence_accuracy:.2%}"
    )

    print(
        "Average evidence coverage:",
        f"{average_evidence_coverage:.2%}"
    )

    print(
        "Citation accuracy:",
        f"{citation_accuracy:.2%}"
    )

    print(
        "\nEnd-to-end accuracy:",
        f"{overall_accuracy:.2%}"
    )

    if overall_average_distance is not None:

        print(
            "Average retrieval distance:",
            f"{overall_average_distance:.4f}"
        )

    print(
        "\nOverall result:",
        "PASS" if passed == total else "NEEDS IMPROVEMENT"
    )

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
