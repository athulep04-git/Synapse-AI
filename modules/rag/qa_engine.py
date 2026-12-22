
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


MODEL_NAME = "google/flan-t5-base"


class QAEngine:

    def __init__(self):

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print("Loading QA model...")
        print("Device:", self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_NAME
        ).to(self.device)

        self.model.eval()

    def generate_answer(self, question, retrieved_chunks):

        if not retrieved_chunks or retrieved_chunks[0]["score"] < 0.40:
            return {
                "answer": "The information could not be found in the document.",
                "sources": []
            }
        
        # Keep only the three highest-ranked passages
        selected_chunks = retrieved_chunks[:3]
        # Reject questions with low retrieval similarity
        similarity_threshold = 0.30

        best_score = max(
            chunk["score"] for chunk in retrieved_chunks
        )

        if best_score < similarity_threshold:
            return {
                "answer": "The information could not be found in the document.",
                "sources": []
            }
        context_parts = []
        sources = []
        context_tokens = 0

        # Reserve tokens for instructions and the question
        max_context_tokens = 350

        for chunk in selected_chunks:

            passage = (
                f"Page {chunk['page']}: "
                f"{chunk['text']}"
            )

            tokens = self.tokenizer.encode(
                passage,
                add_special_tokens=False
            )

            remaining = max_context_tokens - context_tokens

            if remaining <= 0:
                break

            tokens = tokens[:remaining]

            passage = self.tokenizer.decode(
                tokens,
                skip_special_tokens=True
            )

            context_parts.append(passage)
            context_tokens += len(tokens)

            sources.append({
                "page": chunk["page"],
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"]
            })

        context = "\n".join(context_parts)

        prompt = f"""
Answer the question using the document passages.

Give a complete and direct answer.
Use only information supported by the passages.
If the answer is absent, say it could not be found.

Passages:
{context}

Question: {question}

Answer:
"""

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(self.device)

        with torch.no_grad():

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=120,
                num_beams=4
            )

        answer = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        return {
            "answer": answer,
            "sources": sources
        }
