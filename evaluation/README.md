# Evaluation

Holds the corpus and (in Stage 2) the harness that measures retrieval and
answer quality.

## Sample corpus

```bash
cd backend && python -m scripts.make_sample_docs
```

Writes `datasets/sample_documents/`: a 3-page PDF handbook, a DOCX service
agreement, a headcount CSV and a markdown security policy. The content is
invented but internally consistent, so questions about it have verifiable
answers. It is generated rather than committed, so it is gitignored.

## Planned metrics

| Area | Metrics |
|---|---|
| Retrieval | Precision@K, Recall@K, MRR, nDCG |
| Answers | faithfulness, answer relevance |
| Citations | citation correctness, source coverage |
| System | latency, throughput |
| Cost | tokens per query, cost per document |

## Planned comparison

1. Vector search only (current behaviour)
2. Hybrid (BM25 + vector)
3. Hybrid + cross-encoder reranking
4. GraphRAG-enhanced retrieval

The built-in extractive LLM provider is the control arm: it is deterministic
and copies sentences verbatim from retrieved context, so a change in answer
quality between runs is attributable to retrieval rather than to model variance.

**No numbers are published until they are measured on a real corpus.**
