# Evaluation

Measured retrieval and answer quality for every retrieval strategy in the
platform. Every number below was produced by `backend/scripts/evaluate.py` on
this machine; the raw JSON and generated reports are in `results/`.

```bash
cd backend
python -m scripts.make_sample_docs                                   # build the corpus
python -m scripts.evaluate --embeddings hashing --tag offline        # no downloads
python -m scripts.evaluate --embeddings sentence-transformers \
                           --cross-encoder --tag semantic            # real models
python -m scripts.evaluate --no-conversations                        # single-turn only
```

The harness builds a throwaway SQLite database, indexes the corpus once, and
runs every arm in the same process against the same index, so a difference in
the numbers is attributable to the arm and not to re-indexing or machine state.

## Setup

- **Corpus**: 24 documents, 32 chunks. Built to be hard rather than
  flattering: two editions of the same handbook with every entitlement
  changed, and three vendor agreements sharing a clause structure with
  different fees, SLAs and notice periods. Finding "a monthly fee" is easy;
  finding *Harrow's* fee rather than *Castellan's* is the actual task.
- **Questions**: 53 answerable, 5 unanswerable, in `datasets/questions.json`.
  Tagged `lexical` (turns on an exact token), `semantic` (paraphrases the
  source) or `mixed`, so the comparison cannot be rigged by picking a family.
- **Relevance**: a chunk counts as relevant when its document is one the
  ground truth names and, for the PDFs, its page span overlaps the expected
  page. The total relevant count comes from scanning the whole corpus, which
  is what makes recall and nDCG honest rather than self-graded.
- **Conversations**: 8 threads, 24 turns, in `datasets/conversations.json`.
  Replayed in order with history accumulating as the chat API builds it.
- **Generation**: the deterministic extractive provider, so answer-quality
  differences come from retrieval rather than from model sampling.

## Results — semantic stack

`all-MiniLM-L6-v2` embeddings, `ms-marco-MiniLM-L-6-v2` cross-encoder, CPU.

| Arm | P@1 | MRR | nDCG@5 | nDCG@10 | R@5 | Hit@3 | p50 ms |
|---|---|---|---|---|---|---|---|
| Vector only | 0.774 | 0.864 | 0.869 | 0.879 | 0.909 | 0.962 | 30 |
| BM25 only | 0.906 | 0.947 | 0.920 | 0.927 | 0.947 | 1.000 | 2 |
| Hybrid (RRF) | 0.849 | 0.925 | 0.912 | 0.916 | 0.947 | 1.000 | 25 |
| Hybrid (weighted) | 0.925 | 0.962 | 0.935 | 0.937 | 0.951 | 1.000 | 22 |
| Hybrid + proximity rerank | 0.925 | 0.962 | 0.932 | 0.949 | 0.947 | 1.000 | 24 |
| **Hybrid + cross-encoder** | **0.962** | **0.981** | **0.943** | **0.964** | **0.951** | 1.000 | 2052 |

MRR by question family:

| Arm | lexical | mixed | semantic |
|---|---|---|---|
| Vector only | 0.833 | 0.825 | 0.964 |
| BM25 only | 0.859 | 0.981 | 0.964 |
| Hybrid (RRF) | 0.846 | 0.923 | 1.000 |
| Hybrid (weighted) | 0.846 | 1.000 | 1.000 |
| Hybrid + proximity rerank | 0.846 | 1.000 | 1.000 |
| Hybrid + cross-encoder | 0.923 | 1.000 | 1.000 |

Answer quality:

| Arm | Correct | CiteDoc | CitePrec | Refused |
|---|---|---|---|---|
| Vector only | 0.660 | 0.943 | 0.753 | 0.200 |
| BM25 only | 0.717 | 0.962 | 0.742 | 0.200 |
| Hybrid (RRF) | 0.717 | 0.962 | 0.742 | 0.200 |
| Hybrid (weighted) | 0.774 | 1.000 | 0.792 | 0.200 |
| Hybrid + proximity rerank | 0.774 | 1.000 | 0.788 | 0.200 |
| Hybrid + cross-encoder | 0.755 | 1.000 | 0.808 | 0.200 |

## Results — offline stack

Built-in hashing embedder, no model downloads.

| Arm | P@1 | MRR | nDCG@5 | R@5 | Hit@3 | p50 ms |
|---|---|---|---|---|---|---|
| Vector only | 0.660 | 0.764 | 0.739 | 0.828 | 0.811 | 1 |
| BM25 only | 0.906 | 0.947 | 0.920 | 0.947 | 1.000 | 1 |
| Hybrid (RRF) | 0.792 | 0.855 | 0.841 | 0.906 | 0.925 | 2 |
| Hybrid (weighted) | 0.868 | 0.917 | 0.895 | 0.940 | 0.943 | 1 |
| **Hybrid + proximity rerank** | **0.906** | **0.947** | **0.926** | 0.943 | 1.000 | 3 |

## Results — multi-turn

8 conversations, 24 turns: 15 self-contained, 4 keyword follow-ups, 5
referent-only follow-ups. History accumulates exactly as the chat API builds
it, so this exercises the real code path.

Semantic stack:

| Arm | AnswerStable | CiteStable | SelfMRR | KeywordMRR | ReferentMRR | ResolvedMRR | ReferentGap |
|---|---|---|---|---|---|---|---|
| Vector only | 1.000 | 1.000 | 0.867 | 0.333 | 0.235 | 1.000 | 0.765 |
| BM25 only | 1.000 | 1.000 | 0.933 | 0.786 | 0.433 | 1.000 | 0.567 |
| Hybrid (RRF) | 1.000 | 1.000 | 0.933 | 0.786 | 0.433 | 1.000 | 0.567 |
| Hybrid (weighted) | 1.000 | 1.000 | 0.967 | 0.750 | 0.307 | 1.000 | 0.693 |
| Hybrid + proximity rerank | 1.000 | 1.000 | 0.967 | 0.786 | 0.567 | 1.000 | 0.433 |
| **Hybrid + cross-encoder** | 1.000 | 1.000 | **1.000** | **0.833** | **0.700** | 1.000 | **0.300** |

Offline stack:

| Arm | AnswerStable | CiteStable | SelfMRR | KeywordMRR | ReferentMRR | ResolvedMRR | ReferentGap |
|---|---|---|---|---|---|---|---|
| Vector only | 1.000 | 1.000 | 0.967 | 0.781 | 0.400 | 1.000 | 0.600 |
| BM25 only | 1.000 | 1.000 | 1.000 | 0.786 | 0.457 | 1.000 | 0.543 |
| Hybrid (RRF) | 1.000 | 1.000 | 1.000 | 0.786 | 0.457 | 1.000 | 0.543 |
| Hybrid (weighted) | 1.000 | 1.000 | 1.000 | 0.781 | 0.500 | 1.000 | 0.500 |
| **Hybrid + proximity rerank** | 1.000 | 1.000 | 0.967 | 0.786 | **0.667** | 1.000 | **0.333** |

How to read these:

- **`AnswerStable` / `CiteStable`** — a self-contained question asked after
  unrelated turns must give the same answer it gives cold. Below 1.0 means
  conversation state is leaking into answering.
- **`KeywordMRR`** — follow-ups that still name something discriminating
  ("And Castellan Freight?").
- **`ReferentMRR`** — follow-ups that name nothing ("What service level does
  it require?"). Every candidate contract contains "service level"; only the
  pronoun separates them.
- **`ResolvedMRR`** — the same questions in fully specified form: the ceiling
  a query rewriter would approach.
- **`ReferentGap`** — `ResolvedMRR` minus `ReferentMRR`, over the hard cases
  only. This is the measured cost of not having query rewriting.

## Multi-turn findings

**Stability is 1.000 across every arm, and that is the point.** This arm was
added specifically because the single-turn set could never have caught the
history-contamination bug — it asks every question in isolation. The metric is
not decorative: `tests/test_multiturn.py` injects a provider that lets history
change its answer and asserts stability drops to 0.0, so the detector is
itself tested.

**Referent-only follow-ups are where the system is weakest.** Even the best
configuration loses 0.300 MRR to unresolved pronouns, and plain dense search
loses 0.765. Since `ResolvedMRR` is a perfect 1.000 everywhere, retrieval
handles these questions flawlessly once the referent is filled in — the
failure is entirely in not resolving it. That is a precise, quantified case
for query rewriting rather than a hunch.

**Better retrieval compensates, but cannot substitute.** The gap narrows from
0.765 (vector only) to 0.300 (hybrid + cross-encoder) because stronger
retrieval extracts more from the little the elliptical question gives. It
never closes, because the missing information is not in the query at all.

**Keyword follow-ups are mostly fine, and would have hidden this.** At
0.786-0.833 they look acceptable; averaged with the hard cases they would have
produced a single reassuring number around 0.6 and buried the real finding.
Splitting the two was the difference between a metric and an alibi.

**Dense search alone is unusually bad at keyword follow-ups** (0.333 against
BM25's 0.786). "And Castellan Freight?" is almost pure exact-token matching,
which is precisely the failure mode hybrid search exists to cover.

## What the numbers actually say

**Hybrid plus reranking is the best configuration, and reranking is where the
quality is.** The full pipeline reaches MRR 0.981 and P@1 0.962 against 0.864
for dense search alone. Reranking alone contributes more than the choice of
fusion strategy.

**The two retrievers fail in opposite directions, which is the whole argument
for hybrid.** Dense search scores 0.964 MRR on paraphrased questions and 0.833
on questions that turn on an exact token. BM25 is close to the mirror image at
0.964 / 0.859. Neither is good at both; fused and reranked, the pipeline
reaches 1.000 / 0.923.

**With the offline fallback, hybrid is worse than BM25 alone** — MRR 0.855
against 0.947. That is not a bug. The fallback embedder is itself a lexical
model, so fusing it with BM25 blends a strong lexical signal with a weak one
and rank fusion weights both lists equally. Running without
sentence-transformers, BM25 alone would rank better than the shipped default;
the capability endpoint warns about exactly this.

**The cross-encoder is the best ranker and costs ~85x the latency** — MRR
0.981 at 2052 ms p50, against 0.962 at 24 ms for the proximity heuristic.
`RERANK_PROVIDER=auto` therefore takes the cheap option, because two seconds
on every question is a real product cost. That is a latency decision, not a
quality one, and on a GPU it reverses.

**Weighted fusion beats RRF when nothing reranks after it** (0.962 vs 0.925
semantic, 0.917 vs 0.855 offline). With only two retrievers, one much stronger
than the other, RRF's equal rank weighting gives away the stronger signal's
confidence. Once a reranker runs, the gap closes to nothing — both reach
0.962 — because the reranker reorders the top-k anyway. RRF stays the default
because the recommended configuration includes reranking, and RRF has no
per-query normalisation to destabilise as the corpus grows.

## A result that reversed, and why it matters

An earlier run of this harness had the cross-encoder **losing** to the
proximity heuristic (0.956 vs 0.972), and the default was set accordingly.

That was wrong, and the harness itself did not catch it. The cause was a
chunking bug: `_overlap_tail` carried whole sentences, and text with no
sentence punctuation — CSV rows, tables — splits into one enormous "sentence",
so each chunk carried its entire predecessor forward as overlap. The index
held 43 chunks where 32 were warranted, many near-identical. Duplicated
candidates hurt the cross-encoder more than the heuristic, inverting the
ranking.

It surfaced by reading actual demo output and noticing that one answer cited
five chunks that were obviously the same text. After the fix, every arm
improved and the conclusion flipped.

Reading output turned up two more defects the metrics alone had not flagged,
both in answer composition rather than retrieval:

- Chat history was concatenated into the question string before being handed
  to the provider, so the extractive scorer ranked sentences against every
  earlier turn. Asking about leave and then about an employee id returned a
  leave answer. History is now a separate parameter that scoring providers
  ignore. The harness never caught this because it asks each question
  independently — a gap in the harness, not just in the code. That gap is now
  closed: the multi-turn arm replays real conversations and scores stability,
  and a test proves the metric fails when contamination is reintroduced.
- Tabular text has no terminal punctuation, so a whole CSV chunk was treated
  as one enormous sentence and never selected. Splitting on blank lines fixed
  it; splitting on *every* newline made things worse, because PDF extraction
  hard-wraps prose mid-sentence — that variant dropped correctness from 0.774
  to 0.623 and was reverted on the measurement.

The lesson worth keeping: a benchmark measures the pipeline you have, not the
one you think you have. Metrics that look plausible are not evidence the
pipeline underneath them is correct.

## The honest negative result: refusal

Every arm refuses only 0.200 of the unanswerable questions. The system answers
four out of five questions the corpus cannot support.

This is a pre-existing weakness that Stage 1's 7-chunk corpus was too small to
reveal — not a regression introduced by hybrid search. Three of the five
unanswerable questions deliberately share vocabulary with the corpus
("revenue forecast", "Project Beacon", "policy on working from another
country"), so retrieval returns plausible-looking text and the extractive
provider, which only scores term overlap, finds something to say about it.

Gating answers on evidence strength was measured and rejected as a default:

| `ANSWER_MIN_EVIDENCE` | Correct | CiteDoc | Refused |
|---|---|---|---|
| none | 0.774 | 1.000 | 0.200 |
| weak (default) | 0.774 | 1.000 | 0.200 |
| moderate | 0.566 | 0.660 | 0.800 |

Gating at `moderate` buys 0.60 of refusal for 0.21 of correctness — it wrongly
refuses roughly eleven answerable questions to catch three unanswerable ones.
The knob ships, defaulted off, for corpora where a wrong answer costs more
than a missing one.

**The real fix is a hosted LLM** following the grounding rules in
`app/rag/prompts.py`, which can judge whether retrieved text actually answers
the question instead of counting shared words. **That has not been measured
here**, because it needs an API key. Until it is, treat 0.200 as the floor the
offline stack provides, not as the platform's ceiling.

## Limits of this evaluation

Stated plainly, because they bound how much the numbers above are worth:

1. **32 chunks and 58 questions is small.** Differences under roughly 0.03 MRR
   are within noise at this size. The spec's own guidance is 100-200 questions.
2. **The corpus is synthetic, and the same author wrote the documents and the
   questions.** That risks questions unconsciously matching document phrasing.
   Measuring on real documents is the only way to remove that bias.
3. **`CitePrec` is structural, not semantic.** It checks that a citation points
   at a document the ground truth marks relevant. It cannot catch a claim that
   is subtly wrong while citing the right document. Real faithfulness
   evaluation needs human judgement or an LLM judge; neither is implemented.
4. **Latency is single-machine CPU**, retrieval only — generation excluded.
   The cross-encoder figure in particular is a CPU number and should not be
   read as its cost on a GPU.
5. **No significance testing.** With 53 questions per arm these are point
   estimates without confidence intervals.
6. **The multi-turn set is smaller still** — 24 turns, of which only 5 are
   referent-only. `ReferentGap` is the least statistically secure number here
   and should be read as "large" rather than as a precise quantity.
7. **Stability uses exact text equality** for `AnswerStable`, which is
   meaningful for the deterministic extractive provider and too strict for a
   sampling model. With a hosted LLM, read `CiteStable` instead.

## Planned

- **Query rewriting**, now the best-evidenced next feature: the measured cost
  of not having it is 0.300-0.765 MRR on referent-only follow-ups, against a
  ceiling of 1.000
- GraphRAG retrieval as a further arm
- An LLM-judged faithfulness metric to replace the structural proxy
- Confidence intervals via bootstrap resampling over questions
