
from rank_bm25 import BM25Okapi
import re


class BM25Retriever:

    def __init__(self):
        self.bm25 = None
        self.documents = []

    def tokenize(self, text):

        return re.findall(r"\b\w+\b", text.lower())

    def build_index(self, chunks):

        self.documents = chunks

        tokenized_documents = [
            self.tokenize(chunk["text"])
            for chunk in chunks
        ]

        self.bm25 = BM25Okapi(tokenized_documents)

        print("BM25 index created successfully!")
        print("Total documents:", len(self.documents))

    def search(self, query, top_k=5):

        if self.bm25 is None:
            raise ValueError("Build the BM25 index before searching.")

        query_tokens = self.tokenize(query)

        scores = self.bm25.get_scores(query_tokens)

        top_indices = scores.argsort()[::-1][:top_k]

        results = []

        for index in top_indices:

            results.append({
                "text": self.documents[index]["text"],
                "page": self.documents[index]["page"],
                "chunk_id": self.documents[index]["chunk_id"],
                "score": float(scores[index])
            })

        return results
