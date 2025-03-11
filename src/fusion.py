from typing import List, Dict

class HybridFuser:
    """Blends results from different retrieval methods."""
    
    def __init__(self, alpha: float = 0.5, rrf_k: int = 60):
        self.alpha = alpha
        self.rrf_k = rrf_k

    def rrf(self, rankings: List[List[str]]) -> Dict[str, float]:
        """Reciprocal Rank Fusion."""
        scores = {}
        for rank_list in rankings:
            for rank, doc_id in enumerate(rank_list):
                scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (self.rrf_k + rank + 1)
        return dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))

    def convex_combination(self, keyword_scores: Dict[str, float], vector_scores: Dict[str, float]) -> Dict[str, float]:
        """Alpha-weighted score blending."""
        combined = {}
        all_ids = set(keyword_scores.keys()) | set(vector_scores.keys())
        for doc_id in all_ids:
            k_score = keyword_scores.get(doc_id, 0)
            v_score = vector_scores.get(doc_id, 0)
            combined[doc_id] = (self.alpha * v_score) + ((1 - self.alpha) * k_score)
        return dict(sorted(combined.items(), key=lambda x: x[1], reverse=True))
