# Hybrid Search Experiments (hybrid-search-experiments)

Researching optimal blending strategies for Keyword (BM25) and Vector Search.

## Research Motivation
Which is better: Reciprocal Rank Fusion (RRF) or Convex Combination (Alpha-weighting)? This repository provides a playground to benchmark these techniques on various datasets to find the "sweet spot" for hybrid retrieval.

## Architecture
- **BM25 Engine**: Pure keyword-based retrieval.
- **Vector Engine**: Dense retrieval using BERT/Ada.
- **Fusion Layer**: Implements RRF, Alpha-weighting, and Cross-encoders.

## Installation
```bash
pip install -r requirements.txt
```

## Usage
```python
from hybrid_search.fusion import HybridFuser

fuser = HybridFuser(alpha=0.7)
results = fuser.blend(keyword_results, vector_results)
```

## Roadmap
- [ ] Implement Auto-Alpha tuning via Bayesian Optimization.
- [ ] Add support for SPLADE (Sparse Vector) models.
- [ ] Benchmark on BEIR datasets.

## License
MIT
