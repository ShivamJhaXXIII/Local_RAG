"""Local text embeddings using transformers and torch."""

import torch
from transformers import AutoTokenizer, AutoModel
from vector_index import VectorIndex


class LocalEmbedding:

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", distance_metric: str = "cosine",):
        """
        Load the embedding model and create the vector index.
        """
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"[LocalEmbedding] Loading {self.model_name} on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        print("[LocalEmbedding] Model ready.")

        self.index = VectorIndex(distance_metric=distance_metric, embedding_fn=self._embed_text,)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _mean_pool(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Average token vectors while ignoring padding.
        """
        mask_expanded = attention_mask.unsqueeze(-1).float()
        sum_embeddings = (last_hidden_state * mask_expanded).sum(dim=1)
        token_counts = mask_expanded.sum(dim=1).clamp(min=1e-9)
        return sum_embeddings / token_counts

    def _embed_text(self, text: str) -> list[float]:
        """
        Embed one string and return a Python list.
        """
        return self.get_embeddings([text])[0].tolist()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_embeddings(self, texts: list[str]) -> torch.Tensor:
        """
        Embed a list of strings.
        """
        batch = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        batch = {name: value.to(self.device) for name, value in batch.items()}

        with torch.no_grad():
            output = self.model(**batch)

        embeddings = self._mean_pool(output.last_hidden_state, batch["attention_mask"])
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        return embeddings.cpu()

    def build_index(self, chunks: list[str]) -> None:
        """
        Build the vector index from a list of text chunks.
        """
        embeddings = self.get_embeddings(chunks)
        for chunk, embedding in zip(chunks, embeddings):
            self.index.add_vector(embedding.tolist(), {"content": chunk})
        print(f"[LocalEmbedding] Indexed {len(chunks)} chunks.")

    def search(self, question: str, k: int = 3) -> list[tuple[dict, float]]:
        """
        Find the closest text chunks for a question.
        """
        return self.index.search(question, k=k)

    def get_context(self, question: str, k: int = 3) -> str:
        """
        Join the best matching chunks into one context string.
        """
        results = self.search(question, k=k)
        return "\n\n---\n\n".join(doc["content"] for doc, _ in results)


