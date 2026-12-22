
import faiss
import numpy as np

from modules.rag.embeddings import EmbeddingModel


class SemanticRetriever:

    def __init__(self):
        self.embedder = EmbeddingModel()
        self.index = None
        self.documents = []

    def build_index(self, chunks):

        self.documents = chunks

        texts = [chunk["text"] for chunk in chunks]

        embeddings = self.embedder.generate_embeddings(texts)

        embeddings = np.asarray(embeddings, dtype="float32")

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)

        self.index.add(embeddings)

        print("FAISS index created successfully!")
        print("Total vectors:", self.index.ntotal)

    def search(self, query, top_k=5):

        if self.index is None:
            raise ValueError("Build the index before searching.")

        query_embedding = self.embedder.generate_embeddings([query])

        query_embedding = np.asarray(
            query_embedding,
            dtype="float32"
        )

        scores, indices = self.index.search(query_embedding, top_k)

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index == -1:
                continue

            results.append({
                "text": self.documents[index]["text"],
                "page": self.documents[index]["page"],
                "chunk_id": self.documents[index]["chunk_id"],
                "score": float(score)
            })

        return results
