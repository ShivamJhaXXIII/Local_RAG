"""Small in-memory vector index with cosine or Euclidean search."""

import math
from typing import Optional, Any, List, Dict, Tuple


class VectorIndex:

    def __init__(self, distance_metric: str = "cosine", embedding_fn=None):
        """
        Create an empty index.
        """
        if distance_metric not in ["cosine", "euclidean"]:
            raise ValueError("distance_metric must be 'cosine' or 'euclidean'")

        self.vectors: List[List[float]] = []
        self.docs: List[Dict[str, Any]] = []
        self._dim: Optional[int] = None
        self._metric = distance_metric
        self._embed_fn = embedding_fn

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_document(self, document: Dict[str, Any]):
        """
        Embed a document and store it.
        """
        if not self._embed_fn:
            raise ValueError("Embedding function not provided during initialization.")
        if not isinstance(document, dict):
            raise TypeError("Document must be a dictionary.")
        if "content" not in document:
            raise ValueError("Document dictionary must contain a 'content' key.")

        content = document["content"]
        if not isinstance(content, str):
            raise TypeError("Document 'content' must be a string.")

        vector = self._embed_fn(content)
        self.add_vector(vector=vector, document=document)

    def add_vector(self, vector: List[float], document: Dict[str, Any]):
        """
        Store a vector and its document.
        """
        if not isinstance(vector, list) or not all(
            isinstance(x, (int, float)) for x in vector
        ):
            raise TypeError("Vector must be a list of numbers.")
        if not isinstance(document, dict):
            raise TypeError("Document must be a dictionary.")
        if "content" not in document:
            raise ValueError("Document dictionary must contain a 'content' key.")

        if not self.vectors:
            self._dim = len(vector)
        elif len(vector) != self._dim:
            raise ValueError(
                f"Inconsistent vector dimension. Expected {self._dim}, got {len(vector)}"
            )

        self.vectors.append(list(vector))
        self.docs.append(document)

    def search(self, query: Any, k: int = 1) -> List[Tuple[Dict[str, Any], float]]:
        """
        Return the closest documents for a query.
        """
        if not self.vectors:
            return []

        if isinstance(query, str):
            if not self._embed_fn:
                raise ValueError("Embedding function not provided for string query.")
            query_vector = self._embed_fn(query)
        elif isinstance(query, list) and all(isinstance(x, (int, float)) for x in query):
            query_vector = query
        else:
            raise TypeError("Query must be either a string or a list of numbers.")

        if self._dim is None:
            return []

        if len(query_vector) != self._dim:
            raise ValueError(
                f"Query vector dimension mismatch. Expected {self._dim}, got {len(query_vector)}"
            )

        if k <= 0:
            raise ValueError("k must be a positive integer.")

        dist_func = self._cosine_distance if self._metric == "cosine" else self._euclidean_distance

        distances = [
            (dist_func(query_vector, stored_vector), self.docs[i])
            for i, stored_vector in enumerate(self.vectors)
        ]
        distances.sort(key=lambda item: item[0])

        return [(doc, dist) for dist, doc in distances[:k]]

    # ------------------------------------------------------------------
    # Distance functions
    # ------------------------------------------------------------------

    def _euclidean_distance(self, vec1: List[float], vec2: List[float]) -> float:
        """
        Straight-line distance between two vectors.
        """
        if len(vec1) != len(vec2):
            raise ValueError("Vectors must have the same dimension")
        return math.sqrt(sum((p - q) ** 2 for p, q in zip(vec1, vec2)))

    def _cosine_distance(self, vec1: List[float], vec2: List[float]) -> float:
        """
        Distance based on cosine similarity.
        """
        if len(vec1) != len(vec2):
            raise ValueError("Vectors must have the same dimension")

        mag1 = self._magnitude(vec1)
        mag2 = self._magnitude(vec2)

        if mag1 == 0 and mag2 == 0:
            return 0.0
        elif mag1 == 0 or mag2 == 0:
            return 1.0

        cosine_similarity = self._dot_product(vec1, vec2) / (mag1 * mag2)
        cosine_similarity = max(-1.0, min(1.0, cosine_similarity))

        return 1.0 - cosine_similarity

    # ------------------------------------------------------------------
    # Vector math helpers
    # ------------------------------------------------------------------

    def _dot_product(self, vec1: List[float], vec2: List[float]) -> float:
        if len(vec1) != len(vec2):
            raise ValueError("Vectors must have the same dimension")
        return sum(p * q for p, q in zip(vec1, vec2))

    def _magnitude(self, vec: List[float]) -> float:
        return math.sqrt(sum(x * x for x in vec))

    # ------------------------------------------------------------------
    # Dunder methods
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.vectors)

    def __repr__(self) -> str:
        has_embed_fn = "Yes" if self._embed_fn else "No"
        return (
            f"VectorIndex(count={len(self)}, dim={self._dim}, "
            f"metric='{self._metric}', has_embedding_fn='{has_embed_fn}')"
        )


###############
# Example usage
###############

# index = VectorIndex(distance_metric="cosine")
# index.add_vector([1.0, 0.0, 0.0], {"content": "red"})
# index.add_vector([0.0, 1.0, 0.0], {"content": "green"})
# index.add_vector([0.0, 0.0, 1.0], {"content": "blue"})
# results = index.search([1.0, 0.1, 0.0], k=2)
# for doc, distance in results:
#     print(f"Distance: {distance:.4f}  |  Content: {doc['content']}")