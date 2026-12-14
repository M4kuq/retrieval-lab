# Evaluation specification

## Relevance levels

The default level is `document`. A ranked chunk list is collapsed to parent
documents by keeping only the first occurrence of each document. This prevents a
retriever from gaining artificial credit by returning many chunks from one relevant
document.

Chunk relevance compares `SearchResult.chunk_id` directly and is introduced after
the initial vertical slice. Evaluation must never infer the relevance level from
which fields happen to be populated.

## Stable ranking

Retrievers order by descending score and then ascending chunk identifier. Ranks are
recomputed after stable ordering and after document collapse. NaN, infinity,
duplicate chunk identifiers, invalid ranks, and empty identifiers violate the
retriever contract.

## Metrics

For a ranked identifier sequence `R`, positive relevant set `G`, and cutoff `k`:

- HitRate@k is 1 when `R[:k]` intersects `G`, otherwise 0.
- Recall@k is `|R[:k] intersect G| / |G|`.
- Precision@k is `|R[:k] intersect G| / k`; missing positions count as non-relevant.
- MRR@k is the reciprocal rank of the first relevant item in `R[:k]`, or 0.
- nDCG@k uses gain `2**relevance - 1` and logarithmic discount `log2(rank + 1)`.
- AP@k averages precision at each relevant hit and divides by `min(|G|, k)`.
- F1@k is the harmonic mean of Precision@k and Recall@k, or 0 when both are 0.
- R-precision is Precision@R, where `R = |G|`: the share of relevant items among
  the first `R` results (missing positions count as non-relevant). It equals
  Recall@R as well and does not depend on `k`; the shared engine reports the
  same value at every cutoff so the per-cutoff schema stays uniform.
- RBP@k (rank-biased precision) is `(1 - p) * sum(rel_i * p**(i - 1))` over
  the first `k` results with binary relevance and persistence `p = 0.95`;
  missing positions count as non-relevant and no residual term is added for
  the unseen tail, matching the truncation of the other @k metrics. The pure
  function `rank_biased_precision` accepts a custom `p` in `(0, 1)`; the
  shared engine always uses the default 0.95.
- ERR@k (expected reciprocal rank) is the cascade-model sum
  `sum((1 / i) * R_i * prod(1 - R_j for j < i))` over the first `k`
  results, where the satisfaction probability of a result with grade
  `g` is `R(g) = (2**g - 1) / 2**g_max` and `g_max` is the largest
  grade for that query (the cascade form used by ir_measures; note
  gdeval instead normalizes by a fixed judgment-scale maximum).
  Missing
  positions have grade 0, so they contribute nothing and do not stop
  the cascade.
- DCG@k (discounted cumulative gain) is the unnormalized numerator of
  nDCG@k: `sum((2**g_i - 1) / log2(i + 1))` over the first `k` results,
  using the same gain and discount as nDCG. Unlike every other metric
  here, DCG@k is not bounded by 1 — its scale depends on the grades
  and the cutoff — so quality gates and comparisons must not assume a
  unit interval for it.

The dataset contract requires at least one positive relevant item, so public metric
functions reject an empty relevant set instead of inventing a denominator.

Aggregate quality values are macro averages across queries. A query is never
silently removed from the denominator because retrieval failed.

## Top-k behavior

Cutoffs are unique positive integers and are normalized into ascending order. A
retriever is called once per query with `max(max(top_k), R)`, where `R` is that
query's number of relevant items, so R-precision is always measured over a
ranking at least `R` deep; smaller cutoffs slice that same ranking. This is a
retriever-contract change: when `R > max(top_k)`, retrievers are asked for
more items than the largest configured cutoff, so a retriever must accept
`top_k` values up to the largest per-query relevant count in the dataset,
and measured search latency reflects the deeper request. For the built-in
hybrid retriever, `candidate_k` must be at least the required depth; the
runner rejects a smaller `candidate_k` with a configuration error before
evaluation instead of failing mid-run. In the
runner's document-level mode the depth counts chunks before collapsing, so a
ranking whose top chunks collapse to fewer than `R` documents can still score
below the cap. Precomputed rankings are evaluated exactly as supplied.

## Keyword baseline

The initial deterministic keyword baseline normalizes query and text with Unicode
NFC and `casefold()`. Query terms are split on whitespace. Each distinct term that
appears as a substring of a chunk contributes one point. Zero-score chunks are not
returned. This is a transparent baseline, not a replacement for BM25.

## BM25 baseline

BM25 uses `log(1 + (N - df + 0.5) / (df + 0.5))`, term-frequency saturation,
and document-length normalization. Scores are ordered descending with chunk ID as
the deterministic tie-break.

The default tokenizer applies Unicode NFC normalization and `casefold()`. Latin
letters and numbers form word tokens. Contiguous CJK text emits character unigrams
and adjacent bigrams so Japanese text without spaces is not reduced to one
sentence-sized token. Callers may replace the tokenizer.

## Shared evaluation engine

Runner-based and precomputed-result evaluation calculate HitRate, Recall,
Precision, MRR, nDCG, AP, F1, R-precision, RBP, ERR, and DCG through the same implementation. Their dataset hash
uses canonical query text, metadata, and graded relevance, allowing the same qrels
to be identified across both entry points.
