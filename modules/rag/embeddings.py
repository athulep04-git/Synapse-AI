from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingModel:

    def __init__(self):
        self.device = "cpu"

        self.model = SentenceTransformer(
            MODEL_NAME,
            device=self.device
        )

    def generate_embeddings(self, texts):
        return self.model.encode(
            texts,
            batch_size=16,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True
        )