
import time

from document_loader import load_document
from chunking import create_chunks
from retriever import SemanticRetriever
from bm25_retriever import BM25Retriever


# Load and prepare the document
documents = load_document("data/sample_document.pdf")
chunks = create_chunks(documents)

# Build both retrieval systems
semantic = SemanticRetriever()
semantic.build_index(chunks)

bm25 = BM25Retriever()
bm25.build_index(chunks)


# Test questions and expected keywords
test_cases = [
    {
        "question": "What is information security?",
        "keywords": [
            "unauthorized access",
            "confidentiality",
            "integrity",
            "availability"
        ]
    },
    {
        "question": "What are the three objectives of information security?",
        "keywords": [
            "confidentiality",
            "integrity",
            "availability"
        ]
    },
    {
        "question": "What is risk management?",
        "keywords": [
            "risk",
            "threat",
            "vulnerability"
        ]
    }
]


def evaluate_retriever(name, retriever, test_cases):

    total_hits = 0
    total_results = 0
    total_time = 0

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    for case in test_cases:

        question = case["question"]
        keywords = case["keywords"]

        start = time.perf_counter()
        results = retriever.search(question, top_k=5)
        elapsed = time.perf_counter() - start

        hits = 0

        for result in results:

            text = result["text"].lower()

            if any(keyword in text for keyword in keywords):
                hits += 1

        total_hits += hits
        total_results += len(results)
        total_time += elapsed

        print("\nQuestion:", question)
        print("Relevant results:", hits, "/", len(results))
        print("Search time:", round(elapsed * 1000, 2), "ms")

        for result in results[:3]:
            print(
                "Page:", result["page"],
                "| Chunk:", result["chunk_id"]
            )

    precision = (
        total_hits / total_results
        if total_results else 0
    )

    print("\nOverall results:")
    print("Keyword-based Precision@5:", round(precision, 3))
    print("Average search time:",
          round(total_time / len(test_cases) * 1000, 2), "ms")


# Compare both methods
evaluate_retriever("SEMANTIC RETRIEVAL (FAISS)", semantic, test_cases)

evaluate_retriever("KEYWORD RETRIEVAL (BM25)", bm25, test_cases)
