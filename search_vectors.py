
import sys
from pathlib import Path

# Resolve project root and src directory.
PROJECT_DIR = Path(__file__).resolve().parent
SRC_DIR = PROJECT_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

from retriever import retrieve_relevant_chunks


# Expected evaluation dataset.
# Relevant questions should retrieve sample.pdf.
# Unanswerable questions should retrieve no relevant chunks.

EVALUATION_DATASET = [
    {
        "question": "How much notice is required before leaving the company?",
        "expected_source": "sample.pdf",
        "answerable": True
    },
    {
        "question": "How many paid leaves do employees receive per year?",
        "expected_source": "sample.pdf",
        "answerable": True
    },
    {
        "question": "What company assets must employees return?",
        "expected_source": "sample.pdf",
        "answerable": True
    },
    {
        "question": "What are the standard working hours?",
        "expected_source": "sample.pdf",
        "answerable": True
    },
    {
        "question": "How much salary does the company provide?",
        "expected_source": None,
        "answerable": False
    },
    {
        "question": "Does the company provide health insurance?",
        "expected_source": None,
        "answerable": False
    }
]


TOP_K = 3


def evaluate_question(test_case):
    question = test_case["question"]
    expected_source = test_case["expected_source"]
    answerable = test_case["answerable"]

    results = retrieve_relevant_chunks(
        question,
        top_k=TOP_K
    )

    retrieved_sources = [
        result["metadata"].get("source", "")
        for result in results
    ]

    relevant_results = [
        result for result in results
        if expected_source
        and result["metadata"].get("source") == expected_source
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
        hit = len(relevant_results) > 0

        precision = (
            len(relevant_results) / len(results)
            if results else 0.0
        )

        passed = hit

    else:
        # For unanswerable questions, retrieval should reject
        # weak matches rather than return irrelevant documents.
        hit = False
        precision = 1.0 if not results else 0.0
        passed = len(results) == 0

    return {
        "question": question,
        "results": results,
        "retrieved_sources": retrieved_sources,
        "hit": hit,
        "precision": precision,
        "average_distance": average_distance,
        "passed": passed,
        "answerable": answerable
    }


def main():

    print("\n========== CLAUSEWISE RAG EVALUATION ==========\n")

    evaluations = []

    for index, test_case in enumerate(EVALUATION_DATASET, start=1):

        print(f"\nTEST CASE {index}")
        print("=" * 65)

        evaluation = evaluate_question(test_case)
        evaluations.append(evaluation)

        print("Question:", evaluation["question"])

        print("\nRetrieved results:")

        if not evaluation["results"]:
            print("No relevant chunks retrieved.")

        for rank, result in enumerate(
            evaluation["results"],
            start=1
        ):
            print(f"\nResult {rank}")
            print("Source:", result["metadata"].get("source"))
            print("Page:", result["metadata"].get("page"))
            print("Distance:", result.get("distance"))
            print("Content:", result["text"][:250], "...")

        print("\nExpected answerable:", evaluation["answerable"])
        print("Hit:", evaluation["hit"])
        print(f"Precision@{TOP_K}: {evaluation['precision']:.2f}")

        if evaluation["average_distance"] is not None:
            print(
                "Average distance:",
                f"{evaluation['average_distance']:.4f}"
            )

        print(
            "Status:",
            "PASS" if evaluation["passed"] else "FAIL"
        )

    # ---------------- METRICS ----------------

    total = len(evaluations)
    passed = sum(item["passed"] for item in evaluations)

    answerable_tests = [
        item for item in evaluations
        if item["answerable"]
    ]

    unanswerable_tests = [
        item for item in evaluations
        if not item["answerable"]
    ]

    hit_rate = (
        sum(item["hit"] for item in answerable_tests)
        / len(answerable_tests)
        if answerable_tests else 0.0
    )

    precision_at_k = (
        sum(item["precision"] for item in answerable_tests)
        / len(answerable_tests)
        if answerable_tests else 0.0
    )

    rejection_rate = (
        sum(item["passed"] for item in unanswerable_tests)
        / len(unanswerable_tests)
        if unanswerable_tests else 0.0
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

    print("\n\n========== FINAL EVALUATION SUMMARY ==========")

    print(f"\nTotal test cases: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")

    print(f"\nHit Rate@{TOP_K}: {hit_rate:.2%}")
    print(f"Average Precision@{TOP_K}: {precision_at_k:.2%}")
    print(f"No-answer rejection rate: {rejection_rate:.2%}")

    if overall_average_distance is not None:
        print(
            "Overall average retrieval distance:",
            f"{overall_average_distance:.4f}"
        )

    print(
        "\nOverall result:",
        "PASS" if passed == total else "NEEDS IMPROVEMENT"
    )

    print("\n" + "=" * 65)


if __name__ == "__main__":
    main()
