from __future__ import annotations

import numpy as np
import torch
from sentence_transformers import CrossEncoder

MODEL_NAME = "BAAI/bge-reranker-base"


class ChunkReranker:
    def __init__(self, model_name: str = MODEL_NAME) -> None:
        if torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"
        self.model_id = model_name
        self.model = CrossEncoder(model_name, device=self.device)

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        if not candidates:
            return []

        pairs = [(query, row["content"]) for row in candidates]
        scores = np.asarray(self.model.predict(pairs), dtype=np.float32).reshape(-1)

        ranked = []
        for row, score in zip(candidates, scores, strict=True):
            item = dict(row)
            item["rerank_score"] = float(score)
            ranked.append(item)

        ranked.sort(key=lambda row: (-row["rerank_score"], row["chunk_id"]))
        return ranked[:top_k]
