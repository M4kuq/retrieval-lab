# Changelog

All notable changes to this project will be documented in this file.

The format is based on Keep a Changelog, and this project follows Semantic
Versioning once the first public release is published.

## [Unreleased]

### Fixed

- `retrieval_metric_explanations()` now keys the average-precision
  explanation by the canonical metric name `ap` instead of `map`, so
  every explanation can be looked up by the metric name used in
  evaluation results (the `ap` text notes that its cross-query mean is
  MAP). `docs/demo.md` now lists all eleven explained metrics instead
  of the original six.

### Documentation

- The CI regression guide and the `examples/ci/retrieval-lab.yaml`
  header now state that the example is gate-only: its `corpus.path` and
  `dataset.path` values are placeholders that do not exist under
  `examples/ci/`, so `validate` and `run` fail on the file as checked
  in and the paths must be replaced with real locations first. The
  `gate` command is unaffected because it reads only `quality_gates`.

### Added

- `BootstrapDelta.to_dict()`: the bootstrap result returned by
  `bootstrap_metric_delta()` now exposes the same machine-readable
  representation as the other comparison records, with every field
  (including a `None` cutoff) in sorted-key form ready for JSON
  serialization.

- Ready-to-run MS MARCO and Natural Questions configuration examples:
  `examples/msmarco-config.yaml` runs the bundled
  `examples/msmarco-mini` dataset (split `train`), and
  `examples/natural-questions-config.yaml` runs
  `examples/nq-mini.jsonl` (Natural Questions has no split, so the
  configuration omits `dataset.split`). Both mirror the existing BEIR
  example and are executed against their fixtures by the example
  integration tests.

- Benchmark loaders from configuration and the CLI: `dataset.format`
  now accepts `beir`, `msmarco`, and `natural_questions` in addition to
  `native_jsonl`, so a downloaded benchmark runs through
  `EvaluationRunner.from_config` and the `validate` / `run` commands
  without Python glue code. `dataset.split` selects the loader split
  for BEIR (default `test`) and MS MARCO (default `train`) and is
  rejected for the other formats, as are non-plain split names.
  Benchmark formats provide their own corpus: `corpus.path` is now
  optional in the typed record, must be omitted for benchmark formats
  (together with `corpus.include`), and stays required for
  `native_jsonl`; `corpus.chunker` settings still apply. The loaders'
  `excluded_query_ids` are recorded in the run manifest instead of
  being dropped, and the Python API records them the same way through
  the new `excluded_query_ids` parameter of `EvaluationRunner` and
  `EvaluationRunner.from_dataset` (precomputed-result evaluation does
  not take the parameter). `schema_version` remains 1, and a ready-to-run
  example ships as `examples/beir-config.yaml`. For `beir` and
  `msmarco` the effective split is recorded in the normalized settings
  (`test` / `train` when omitted), so equivalent configurations share
  one manifest `config` section; existing native configurations keep
  identical manifest `config` sections and run IDs. Through
  `from_config`, a missing or unreadable benchmark dataset raises
  `DatasetValidationError` (the loader error), while configuration
  problems raise `ConfigurationError` as before. Result loading now
  validates a recorded `excluded_query_ids` manifest entry (a sequence
  of unique non-empty strings) and rejects malformed values with
  `EvaluationError`.

- Machine-readable run comparison serialization: `RunComparison.to_dict()`,
  `to_json()`, and `save_json(path)` serialize the complete comparison —
  run IDs, the comparability report, and every retriever's metric
  comparisons with aggregate and per-query deltas and best/worst query
  extremes — in the canonical JSON form used by `EvaluationResult`
  (sorted keys, two-space indent, UTF-8 text with a final newline, atomic
  writes creating parent directories), closing the asymmetry where
  comparisons could only be rendered as HTML. The nested records
  (`ComparabilityReport`, `ComparabilityIssue`, `MetricComparison`,
  `MetricDelta`, and `QueryDeltaExtreme`) each expose the `to_dict()` used
  to build that form. Serialization is one-way: no `from_dict()` is
  provided for comparison results, matching the application-layer
  comparison output, which is also serialization-only.

- Corpus document export: `documents_to_jsonl(documents)` serializes
  documents to the canonical native corpus JSONL format (`id`, `text`,
  and optional `metadata`) deterministically — documents in the given
  order, keys sorted, UTF-8 text with a final newline — and
  `save_documents_to_jsonl(documents, path)` writes that text atomically
  as UTF-8, creating parent directories. This is the corpus counterpart
  of `EvaluationDataset.to_jsonl()` / `save_jsonl()`: documents built
  programmatically or returned by a benchmark loader can now be saved
  and fed to the config pipeline. Corpus JSONL records carry no `source`
  field, so reloading saved output derives each document's `source` from
  the destination file rather than preserving the in-memory value;
  `id`, `text`, and `metadata` round-trip in the canonical form the
  loader produces (NFC-normalized identifiers and text, LF-normalized
  text newlines, and unchanged metadata). The destination path must use
  the `.jsonl` extension, the only one the loader parses as corpus JSONL.

- DCG@k (discounted cumulative gain) as an eleventh retrieval metric:
  `discounted_cumulative_gain_at_k()` returns
  `sum((2**g_i - 1) / log2(i + 1))` over the first `k` results — the
  numerator of nDCG@k, using the same gain and discount, without
  normalization by the ideal DCG — the shared evaluation engine
  reports it as `dcg` at every cutoff, and it is accepted everywhere
  the other metrics are — config `evaluation.metrics`, quality-gate
  names such as `dcg@5`, benchmark reports, and demo explanations.
  Unlike the other metrics, DCG@k values are not bounded by 1: the
  scale depends on the grades and the cutoff, so quality gates must
  not assume a unit interval. Like ERR it needs only the first `k`
  results, so the retrieval depth contract is unchanged.
  Configurations written with the previous ten-, nine-, eight-,
  seven-, or six-metric sets remain readable: the legacy sets are
  accepted and normalized to the current eleven metrics. Benchmark
  reports written with any previous key set remain readable as-is
  (no DCG values are invented for them), provided every retriever in
  a run uses the same key set.

- ERR@k (expected reciprocal rank) as a tenth retrieval metric:
  `expected_reciprocal_rank_at_k()` returns the cascade-model sum
  `sum((1 / i) * R_i * prod(1 - R_j for j < i))` over the first `k`
  results, where `R(g) = (2**g - 1) / 2**g_max` is the satisfaction
  probability of grade `g` and `g_max` is the largest grade for the
  query (per-query normalization; gdeval instead uses a fixed
  judgment-scale maximum), the shared evaluation
  engine reports it as `err` at every cutoff, and it is accepted
  everywhere the other metrics are — config `evaluation.metrics`,
  quality-gate names such as `err@5`, benchmark reports, and demo
  explanations. Like RBP it needs only the first `k` results, so the
  retrieval depth contract is unchanged. Configurations written with
  the previous nine-, eight-, seven-, or six-metric sets remain
  readable: the legacy sets are accepted and normalized to the
  current ten metrics. Benchmark reports written with any previous
  key set remain readable as-is (no ERR values are invented for
  them), provided every retriever in a run uses the same key set.

- RBP (rank-biased precision) as a ninth retrieval metric:
  `rank_biased_precision()` returns the truncated value
  `(1 - p) * sum(rel_i * p**(i - 1))` over the first `k` results with
  binary relevance and persistence `p` (default 0.95, the ir_measures
  default; no residual term is added for the unseen tail), the shared
  evaluation engine reports it as `rbp` at every cutoff using the
  default persistence, and it is accepted everywhere the other metrics
  are — config `evaluation.metrics`, quality-gate names such as
  `rbp@5`, benchmark reports, and demo explanations. Unlike
  R-precision it needs only the first `k` results, so the retrieval
  depth contract is unchanged. Configurations written with the
  previous eight-, seven-, or six-metric sets remain readable: the
  legacy sets are accepted and normalized to the current nine metrics.
  Benchmark reports written with any previous key set remain readable
  as-is (no RBP values are invented for them), provided every
  retriever in a run uses the same key set.

- R-precision as an eighth retrieval metric: `r_precision()` returns
  precision at R, where R is the number of relevant items (equivalently
  recall at R; missing positions count as non-relevant), the shared
  evaluation engine reports it as `r_precision` at every cutoff (the
  value does not depend on the cutoff), retrieval-based evaluation
  requests `max(max(top_k), R)` items per query so the value is not
  capped by the largest cutoff — a retriever-contract change: when
  `R > max(top_k)`, retrievers are asked for more items than the
  largest configured cutoff and measured search latency reflects the
  deeper request — and it is accepted everywhere
  the other metrics are — config `evaluation.metrics`, quality-gate
  names such as `r_precision@5`, benchmark reports, and demo
  explanations. Configurations written with the previous seven- or
  six-metric sets remain readable: the legacy sets are accepted and
  normalized to the current eight metrics. Benchmark reports written
  with either previous key set remain readable as-is (no R-precision
  values are invented for them), provided every retriever in a run
  uses the same key set.

- F1@k as a seventh retrieval metric: `f1_at_k()` returns the harmonic
  mean of precision@k and recall@k (0.0 when both are 0), the shared
  evaluation engine reports it as `f1`, and it is accepted everywhere
  the other metrics are — config `evaluation.metrics`, quality-gate
  names such as `f1@5`, benchmark reports, and demo explanations.
  Configurations written with the previous six-metric set remain
  readable: the legacy set is accepted and normalized to the current
  seven metrics. Benchmark reports written with the previous
  six-metric key set remain readable as-is (no F1 values are invented
  for them), provided every retriever in a run uses the same key set.

- `EvaluationDataset` now has the writing counterpart to `from_jsonl()`:
  `to_jsonl()` serializes deterministically in the canonical native format
  (the same serialization `DatasetDraft.to_jsonl()` produces), and
  `save_jsonl(path)` writes it atomically as UTF-8, creating parent
  directories. Datasets built programmatically or returned by the BEIR /
  MS MARCO / NQ benchmark loaders can now be saved and loaded back through
  `from_jsonl()` and the `dataset.format: native_jsonl` config pipeline,
  with round-trip equality pinned by tests. Export normalizes query and
  relevance identifiers to NFC like the loader (rejecting identifiers that
  would collide after normalization), rejects datasets whose queries carry
  relevance IDs outside the dataset's selected level instead of silently
  dropping them, and escapes U+0085 / U+2028 / U+2029 so every record stays
  on one physical line; `DatasetDraft.to_jsonl()` now shares the same
  record serialization.
- Cache artifact loading now rejects duplicate JSON keys and
  non-finite constants (`NaN`, `Infinity`, `-Infinity`) as corrupt,
  matching the strict parsing of result, dataset, corpus, and dataset
  draft loading. The cache writer only ever emits canonical JSON
  (sorted keys, `allow_nan=False`), so a hand-edited or damaged
  artifact whose duplicate key would previously have silently
  overwritten the earlier value — for example a duplicated
  `schema_version` — is now reported `CORRUPT` instead of a hit.
- Tests pinning the duplicate-metric rejection in result loading:
  `result_from_dict` flattens each `metric@cutoff` mapping and rejects
  a metric that appears twice at the same cutoff, for both aggregate
  and per-query metrics. JSON loading already rejects duplicate keys
  while parsing, and plain dicts cannot hold duplicate keys, so the
  guard is pinned through a programmatic mapping whose iteration
  yields the same key twice; without it the later value would
  silently overwrite the earlier one. Observable behaviour is
  unchanged.
- The `init` CLI command now accepts `--json`, returning the strict,
  machine-readable initialization shape (`command`, `files`) that
  `InitializedProject.to_dict()` and `InitializedProject.to_json()`
  expose, matching the `--json` support of `validate`, `run`,
  `inspect`, `compare`, and `gate`. Files are reported as paths
  relative to the project directory, never as absolute paths. The
  human-readable output and exit statuses are unchanged.
- The `run` CLI command now accepts `--json`, returning the strict,
  machine-readable run shape (`command`, `run_id`, `formats`, `files`)
  that `ExperimentOutput.to_dict()` and `ExperimentOutput.to_json()`
  expose, matching the `--json` support of `validate`, `inspect`,
  `compare`, and `gate`. Only report file names are included, never
  directory paths. The human-readable output and exit statuses are
  unchanged.
- The `validate` CLI command now accepts `--json`, returning the strict,
  machine-readable validation shape (`command`, `document_count`,
  `query_count`, `retrievers`) that `ValidationResult.to_dict()` and
  `ValidationResult.to_json()` expose, matching the `--json` support of
  `inspect`, `compare`, and `gate`. The human-readable output and exit
  statuses are unchanged.
- `SentenceBoundaryChunker`, a second chunking strategy that packs
  Japanese and English sentences up to a character size limit and
  repeats trailing sentences within an overlap character budget.
  It is selectable from typed and YAML configuration as the
  `sentence_boundary` chunker type and is accepted by
  `EvaluationRunner` alongside `FixedSizeChunker`. Run manifests now
  record the chunker type under `chunking.type`, and the chunk hash
  settings include it, so result files written before this change are
  not comparable with new runs.
- The README now documents both chunking strategies in a dedicated
  Chunking strategies section: the direct `SentenceBoundaryChunker`
  usage and the `sentence_boundary` YAML type were missing from the
  README, which showed only the default `recursive_characters`
  configuration. A packaging test pins both strategies in that section.

Changes since 0.1.0rc1, developed under the internal v0.2–v0.4 milestones.
The package version remains 0.1.0rc1 until the next release candidate is
cut.

### Changed

- `BenchmarkDataset.excluded_query_ids` now requires a sequence of
  unique non-empty strings, shared with the runner's validation:
  bare strings, sets, and other non-sequence values are rejected
  with `DatasetValidationError` instead of being iterated, and a
  list is normalized to a tuple. The built-in loaders already pass
  a tuple and are unaffected.

- The benchmark loaders' split validation is slightly stricter as a
  side effect of sharing the plain-file-name rule with the config
  layer: split names with leading or trailing whitespace, containing
  a colon or other Windows-invalid characters (`<>"|?*`), ending in
  a dot, containing non-printable characters, or matching a Windows
  reserved device name (`CON`, `NUL`, `COM0`, …) are now rejected
  with `DatasetValidationError` instead of failing later as a
  missing file (a colon could otherwise form a drive-relative path
  on Windows).

- `CorpusConfig.path` is typed `Path | None` instead of `Path`
  (defaulting to `None`). This is a breaking change for static type
  checkers: downstream code that reads `config.corpus.path` as a
  `Path` must now handle `None`, which occurs for benchmark dataset
  formats. Runtime behaviour for `native_jsonl` configurations is
  unchanged, because `RetrievalConfig` still requires the path there.

- `DatasetDraft.to_jsonl()` now escapes U+0085, U+2028, and U+2029 as
  `\uXXXX` sequences (shared with the new `EvaluationDataset.to_jsonl()`),
  so a query containing those characters stays on one physical line and
  round-trips through `EvaluationDataset.from_jsonl()`. The emitted bytes
  differ from earlier versions only for datasets containing those
  characters.

### Removed

- The chunk-level no-relevance guard in
  `EvaluationRunner._evaluate_query`, which was unreachable. A
  chunk-level runner only exists when a dataset is supplied, and
  `EvaluationDataset` rejects any query without positive chunk
  relevance at construction; the queries-only constructor path always
  runs at document level, where the corresponding guard stays in
  place because a query can carry chunk relevance only. The branch
  now asserts that invariant. Observable behaviour is unchanged, and
  the dataset tests pin the construction-time rejection at both
  relevance levels.
- The `parser.error("a command is required")` fallback at the end of
  the CLI dispatch in `main`, which was unreachable. `build_parser`
  registers the subparsers as required, so `parse_args` exits before
  dispatch when no command is given, and argparse restricts
  `args.command` to the registered commands (`compare`, `dataset`,
  `gate`, `init`, `inspect`, `run`, `validate`). `main` returns from
  every other branch, so only `dataset` can remain; the dispatch now
  asserts that invariant. Observable behaviour is unchanged, and the
  CLI tests pin both the no-command usage error and the registered
  command set the invariant relies on.
- The duplicate chunk evaluation ID guard in the callable retrievers'
  `_evaluation_ids`, which was unreachable through
  `evaluate_retrievers` and `evaluate_async_retrievers`. Both entry
  points pass every ranking through `_validate_items`, which rejects
  duplicate item IDs, and `_normalize_scored_items`, which preserves
  item IDs (it only reorders items and reassigns ranks), and the
  chunk-level evaluation ID is exactly the item ID, so a repeated
  identifier can only occur at document level, where later chunks of
  the same document collapse away; the branch now asserts that
  invariant. Observable behaviour is unchanged, and the callable
  retriever tests pin that duplicate item IDs are rejected by item
  validation in both the sync and async evaluators, and that
  document-level rankings collapse repeated parent documents to their
  first occurrence.
- The error-wrapping guard around `Document` construction in text
  corpus loading, which was unreachable through `load_documents`. The
  loader is the only caller and hands the constructor a source taken
  from `_relative_source` (the file's relative path, which always
  contains its supported suffix and is never blank), text it has just
  checked is non-empty after normalization, and the default empty
  metadata mapping, so every constructor check is already satisfied.
  Observable behaviour is unchanged, and the loader tests pin that a
  text file loads with its relative source as both ID and source with
  newline and NFC normalization applied, and that a blank text file is
  rejected with its path and line.
- The error-wrapping guard around `EvaluationQuery` construction in
  dataset record parsing, which was unreachable through
  `EvaluationDataset.from_jsonl`. Every constructor check is already
  enforced earlier in the same parser with the record's path and line:
  the query ID, query text and relevant IDs pass the non-empty string
  check, the relevant list is non-empty with duplicates rejected (so
  the relevance set handed to the constructor is never empty), and the
  metadata is already normalized to plain JSON values. Observable
  behaviour is unchanged, and the dataset tests pin that a blank query
  text, a blank relevant ID and relevant IDs that collide after NFC
  normalization are rejected with the record's path and line.
  `_validate_relevance_level` also returns the matched plain `str`
  literal instead of the caller's object, so a `str` subclass with a
  stateful `__eq__` cannot make the parser's later comparisons
  disagree about the level; the dataset tests pin that such a level
  is normalized before use.
- The metric-shape mismatch guards in run comparison, which were
  unreachable through `compare_runs`. That entry point only proceeds
  when `check_comparability` reports the runs as comparable, and the
  comparability check blocks on any aggregate metric-shape difference
  between the two runs and on any per-query shape that differs from
  its run's aggregate shape, so every compared metric/cutoff is
  present in both aggregate shapes and in every common query. The
  aggregate loop and the per-query loop in `_metric_comparison` now
  assert those invariants (the candidate aggregate shape is also
  computed once per retriever instead of once per metric).
  Observable behaviour is unchanged, and the comparison tests pin
  that `compare_runs` raises `IncomparableRunError` for both an
  aggregate shape mismatch and a per-query shape mismatch.
- The empty-values guard in answer evaluation `_mean`, which was
  unreachable through its only callers once the result constructor
  normalizes its input. `AnswerEvaluationResult.__post_init__` now
  stores `evaluations` as a plain `tuple` before the emptiness check
  (a falsy non-iterable input raises the same emptiness
  `EvaluationError` as before), so a `tuple` subclass overriding
  `__len__` cannot pass the check while yielding no items; with that
  normalization the constructor rejects empty evaluations, the
  `_mean` calls in `to_dict` always receive at least one value, and
  `_mean_optional` returns `None` without calling `_mean` when every
  value is `None`, so the helper now asserts the invariant.
  Observable behaviour is unchanged for plain tuples, and the answer-evaluation tests pin the empty-result
  rejection (including the lying-`__len__` subclass and non-iterable
  inputs), the subclass normalization, the all-`None` optional means,
  and the non-finite mean rejection in `to_dict`.
- The `request <= 0` guard in the result artifact `_read_bounded`
  loop, which was unreachable for plain-integer limits. Its only
  caller passes a limit validated as a positive integer, and the loop
  raises as soon as the accumulated data exceeds that limit, so every
  iteration starts with `len(data) <= limit` and the computed request
  is always at least 1; the loop now asserts that invariant.
  `_validate_max_bytes` also normalizes the limit to a plain `int`
  (real-type check plus `int.__int__` extraction, before the range
  check), so an `int` subclass overriding arithmetic, comparison or
  `__int__` — or an object spoofing `__class__` — cannot break the
  invariant. Observable behaviour is unchanged for plain integers, and
  the result tests pin the limit cases: growth after `fstat`, short
  reads, files over the byte limit, and an `int`-subclass limit.
- The `request <= 0` guard in the cache artifact `_read_bytes` loop,
  which was unreachable. Its only caller passes a limit validated as a
  positive integer, and the loop raises as soon as the accumulated data
  exceeds that limit, so every iteration starts with
  `len(data) <= limit` and the computed request is always at least 1;
  the loop now asserts that invariant. `_cache_max_bytes` also
  normalizes the limit to a plain `int` (real-type check plus
  `int.__int__` extraction, before the range check), so an `int`
  subclass overriding arithmetic, comparison or `__int__` — or an
  object spoofing `__class__` — cannot break the invariant. Observable
  behaviour is unchanged for plain integers, and the cache tests pin
  the limit cases: growth after `fstat`, short reads, artifacts over
  the byte limit, and an `int`-subclass limit.
- The `relative_delta is None` guard in `_relative_regression`, which
  was unreachable through the public quality-gate APIs. Those APIs
  build their deltas only via `_metric_delta`, whose `_relative`
  helper pairs `None` exclusively with the `baseline_zero` status
  (handled by the preceding branch) and always supplies a float for
  the `defined` status, so the guard could never fire; the branch now
  asserts that invariant. Observable behaviour is unchanged, and the
  existing quality-gate tests pin the defined-status regressed cases
  for both directions, a defined-status improvement, and the
  baseline-zero cases.
- Two unreachable `None` guards in the quality-gate drop-constraint
  blocks (`max_absolute_drop` / `max_relative_drop`). The earlier
  `has_drop` check already requires a baseline, and a gate carrying a
  drop constraint always receives a delta from `_comparison_delta`
  (which returns or raises), so neither value can be `None` there;
  the blocks now assert the same invariant the function already
  asserts when building the comparison. Observable behaviour is
  unchanged.
- Three more unreachable empty guards: the empty-result guard in
  `EvaluationDataset.from_jsonl` (the input text is already checked
  non-empty and every line either raises or appends a query), and the
  `str(Path)` emptiness guards for `cache_dir` in the cache root helper
  and `EvaluationRunner` (blank strings are already rejected and
  `pathlib` normalises an empty path to `.`, so the constructed path
  is never empty under an unmodified `pathlib`). Observable behaviour
  is unchanged.
- Two unreachable empty-result guards in the corpus loaders
  (`load_documents` and `_load_jsonl`). File discovery already raises
  unless at least one supported file is selected, and each loader
  returns at least one document or raises, so the guards could never
  fire; observable behaviour is unchanged.

### Fixed

- Install guidance for the dense extra now uses the real distribution
  name `retrieval-lab-sdk[dense]` in `docs/faq.md`,
  `docs/api-minimum.md`, and the `DenseRetriever`
  `OptionalDependencyError` message. All three previously said
  `retrieval-lab[dense]`, which names a different PyPI project and
  cannot resolve this package's extra; a packaging guard test now
  rejects the wrong name in user-facing docs and sources.

- The benchmark configuration examples (`examples/beir-config.yaml`,
  `examples/msmarco-config.yaml`, and
  `examples/natural-questions-config.yaml`) now declare a `report:`
  block (`output_dir: reports`, `formats: [json]`), so the documented
  `retrieval-lab run` command works on them without a `--format`
  flag. Previously they passed `validate` but `run` failed with
  `ConfigurationError: at least one report format is required`,
  because only the Python API path was covered by the example tests;
  a CLI-path regression test now covers all three configurations.

- `CacheRead` now validates at construction: `status` must be a
  `CacheStatus`, `reason` must be a string or `None`, on a hit the
  `payload` must not be `None` and `reason` must be `None`, and on a
  non-hit the `payload` must be `None`. Previously direct construction
  accepted a non-`CacheStatus` status, a payload on a miss, and a
  reason on a hit, so a read result could be built whose fields
  contradict its status.

- `GateOutput` now validates at construction: `report` must be a
  `QualityGateReport`. Previously direct construction accepted any
  `report` value, so a mistyped output could fail later, when
  `to_dict()` called the report's own `to_dict()`.

- `ComparisonOutput` now validates at construction: `comparison` must
  be a `RunComparison`, and `rows` must be a sequence of
  `ComparisonRow` values (sequences are normalized to tuples).
  Previously direct construction accepted a mistyped comparison or
  non-row entries, so the output could fail later during
  serialization.

- `InspectionOutput` now validates at construction: `result` must be
  an `EvaluationResult`, `query_id` must be a non-blank
  UTF-8-encodable string when present, and `evidence` must be a
  sequence of `QueryEvidence` values (sequences are normalized to
  tuples). Previously direct construction accepted a mistyped result,
  an empty or unencodable query ID, and non-evidence entries.

- `ExperimentOutput` now validates at construction: `result` must be
  an `EvaluationResult`, `formats` must be a sequence of supported
  format names (`csv`, `html`, `json`; sequences are normalized to
  tuples), and `paths` must be a sequence of `os.PathLike[str]`
  values (normalized to a tuple of plain `Path` values). Previously
  direct construction accepted a mistyped result, unsupported format
  names (which `to_dict()` emitted verbatim), and non-path entries.

- `InitializedProject` now validates at construction: `target` must
  be a path (`os.PathLike` values are normalized to plain `Path`),
  `files` must be a sequence of paths (normalized to a tuple of plain
  `Path` values), and every file must lie within `target`. The
  containment check previously ran only inside `to_dict()`, and a
  mistyped direct construction (for example a string `files`) leaked
  a raw `AttributeError` from the public boundary instead of a
  Retrieval Lab exception; the `to_dict()` check is kept as a second
  guard for tampered instances.

- `ValidationResult` now validates at construction: `config` must be
  a `RetrievalConfig`, `document_count` and `query_count` must be
  non-negative integers (booleans rejected), and `retriever_names`
  must be unique non-empty UTF-8-encodable strings (sequences are
  normalized to tuples). Previously direct construction accepted
  negative or boolean counts and duplicate or non-string retriever
  names, and `to_json()` emitted the broken values verbatim.

- `ComparisonRow` now validates at construction, mirroring the
  `MetricDelta` it is copied from by `from_delta`: `retriever` and
  `metric` must be non-empty UTF-8-encodable strings, `cutoff` must be
  a positive integer or `None` (booleans rejected), `baseline`,
  `candidate`, `absolute_delta`, and `relative_delta` must be finite,
  and `relative_status`, `classification`, and `direction` must each
  be one of their known values. Previously direct construction
  accepted NaN or infinite values and bogus labels, so a row could be
  built whose payload fails strict JSON encoding.

- `QueryEvidence` now validates at construction, mirroring the
  `QueryEvaluation` it is flattened from: `retriever` and `query_id`
  must be non-empty UTF-8-encodable strings, `retrieved_ids` must be
  unique non-empty strings, metric names must be unique non-empty
  strings with finite values, `search_latency_ms` must be finite and
  non-negative when present, warnings must be non-empty strings, and
  every `retrieved_ids_by_cutoff` cutoff must be a positive integer
  with unique cutoffs and unique IDs (sequence inputs are normalized
  to tuples). Previously direct construction accepted lone surrogates,
  duplicate metric names (which `to_dict()` silently dropped), NaN
  metric values, and negative or boolean cutoffs.

- `DatasetDraftStatus` now validates at construction: both counts must
  be non-negative integers (booleans rejected) with
  `complete_query_count + len(pending_query_ids) == query_count`,
  pending query IDs must be unique non-empty UTF-8-encodable strings
  (sequences are normalized to tuples), and `relevance_level`,
  `origin`, `review_status`, and `reliability` must each be one of
  their known values (`reliability` is checked against its allowed
  labels only, not re-derived from the provenance fields). Previously
  direct construction accepted inconsistent counts, duplicate or
  surrogate pending IDs, and bogus labels, so a status could be built
  whose `to_json()` payload fails UTF-8 encoding.

- `DatasetInspectionIssue` and `DatasetInspectionReport` now validate at
  construction: the issue `code` must be one of the known inspection
  codes, `message` and every query/relevance ID must be non-empty
  UTF-8-encodable strings (ID sequences are normalized to tuples), the
  report counts must be non-negative integers (booleans rejected),
  `max_relevance_share` must be finite and within [0, 1], and `issues`
  must contain only `DatasetInspectionIssue` values. Previously direct
  construction accepted bogus codes, lone surrogates, negative or
  boolean counts, and NaN shares, so a report could be built whose
  `to_dict()` payload fails UTF-8 encoding or strict JSON encoding.

- The demo comparison records now validate at construction, mirroring
  `SearchResult`: `DemoSearchHit` requires non-empty UTF-8-encodable
  `document_id` / `chunk_id` / `text`, a finite `score`, a positive
  `rank`, and normalizes `metadata` as a validated JSON mapping;
  `DemoRetrieverView` requires a non-empty UTF-8-encodable retriever
  name, a finite non-negative `latency_ms`, and `DemoSearchHit` results;
  and `DemoComparison` requires a non-empty UTF-8-encodable `query`, a
  positive `top_k`, and `DemoRetrieverView` views. Previously direct
  construction accepted lone surrogates and unvalidated metadata, so a
  record could be built whose `to_dict()` payload fails UTF-8 encoding.

- `AnswerReference.query_id` and `GenerationRequest.query_id` / `query`
  now reject text that cannot be encoded as UTF-8 (such as lone
  surrogates) at construction through the shared
  `require_non_empty_string` validation, keeping their existing
  non-empty error messages, so an unencodable query ID is rejected at
  the source instead of only later, when the `AnswerEvaluation` is
  built from it.

- `AnswerEvaluation` now validates every field at construction, like
  the sibling `RagEvaluation` record: the query ID must be a non-empty
  UTF-8-encodable string, the citation and correctness scores must be
  finite numbers between 0.0 and 1.0 (`exact_match`, `token_f1`, and
  `required_fact_coverage` still allow `None`), `latency_ms` and
  `estimated_cost` must be finite and non-negative when present,
  `token_usage` must be a non-negative integer when present,
  `empty_answer` must be a bool, and `failure_type` must be one of the
  declared failure types. Previously an invalid record was accepted
  and only failed later — or not at all — despite `to_dict()` claiming
  a JSON-compatible representation.

- The comparison records now reject text that cannot be encoded as
  UTF-8 (such as lone surrogates) at construction instead of letting
  it fail later during serialization: `ComparabilityIssue.field` and
  `reason`, the `ComparabilityReport` retriever name tuples,
  `MetricDelta` retriever/metric/query ID, `QueryDeltaExtreme.query_id`,
  and the `RunComparison` run IDs and metric names now share the
  `require_non_empty_string` validation already used by
  `BootstrapDelta`, keeping their existing non-empty error messages.
  The recorded `baseline_value` / `candidate_value` payloads of
  `ComparabilityIssue` are unchanged and still validated at
  serialization time by design.

- The aggregation paths for query IDs now reject a query ID that
  passes the string check but is unhashable (such as a `str`
  subclass whose `__hash__` is disabled) with the documented errors,
  instead of leaking a `TypeError` from building a set or counter
  during validation: `EvaluationResult` raises the documented
  `EvaluationError` for its per-retriever query IDs, and
  `evaluate_results` raises the documented `DatasetValidationError`
  for a `RetrievedQueryResult.query_id`. Valid inputs are unchanged.
  A query ID that is both duplicated and unhashable also reports
  the invalid query ID (previously it leaked the same `TypeError`
  before the duplicate or dataset-mismatch check could run).

- `RetrievedQueryResult` now rejects a retrieved identifier that
  passes the string check but is unhashable (such as a `str`
  subclass whose `__hash__` is disabled) with the documented
  `RetrieverContractError` for invalid identifiers, instead of
  leaking a `TypeError` from building a set during validation.
  Valid inputs are unchanged.

- `QueryEvaluation` now rejects a retrieved identifier that passes
  the string check but is unhashable (such as a `str` subclass whose
  `__hash__` is disabled), whether it appears in `retrieved_ids` or in
  `retrieved_ids_by_cutoff`, with the documented `EvaluationError`
  for that identifier, instead of leaking a `TypeError` from building
  a set during validation. Valid inputs are unchanged. One error
  priority change: cutoff evidence that is both over the cutoff and
  unhashable now reports the invalid identifier instead of the
  over-cutoff error; both are `EvaluationError`.

- The RAG context metrics (`context_precision`, `context_recall`, and
  `evaluate_rag_answer`) now reject a context or relevant identifier
  that passes the string check but is unhashable (such as a `str`
  subclass whose `__hash__` is disabled) with the documented
  `EvaluationError` for that identifier, instead of leaking a
  `TypeError` from building a set during validation. Valid inputs are
  unchanged.

- The typed configuration models (`EvaluationConfig.top_k` and
  `.metrics`, `HybridRetrieverConfig.sources`, `ReportConfig.formats`,
  and the retriever-name and quality-gate cross-checks in
  `RetrievalConfig`) now reject an element that passes the type check
  but is unhashable (such as a `str` or `int` subclass whose `__hash__`
  is disabled) with the documented `ConfigurationError` for that field,
  instead of leaking a `TypeError` from building a set during
  validation.

- The binary metric functions (`hit_rate_at_k`, `recall_at_k`,
  `precision_at_k`, `f1_at_k`, `reciprocal_rank`, and
  `average_precision_at_k`) now reject a relevant-identifiers collection
  containing an unhashable element (such as a list, or a `str`
  subclass whose `__hash__` is disabled) with the documented
  `ValueError` for invalid identifiers, instead of leaking a
  `TypeError` from building a set before or during the element check;
  the same leak through an unhashable retrieved identifier is fixed
  the same way. Two side effects of validating elements first: an
  input that is both duplicated and invalid (non-string or empty) now
  raises the invalid-identifier error instead of the uniqueness
  error, and a one-shot iterable (such as a generator) is materialized
  once and evaluated like the equivalent collection instead of
  failing on `len()`. Valid collection inputs are unchanged.

### Added

- A test pinning the runner's warning-free latency path: with 20 or
  more queries, `LatencyStats.from_samples` omits the low-sample p95
  warning, so a full `EvaluationRunner` run reports empty latency
  warnings and leaves every per-query warning tuple empty. Existing
  runner tests all used fewer queries and only covered the warning
  path.
- Tests pinning relevance-grade ID validation in `EvaluationDataset`:
  empty, blank, or non-string grade IDs fail the preceding
  exact-match check, while a string-equal non-`str` key (such as
  `collections.UserString`) passes that check and is rejected by the
  non-empty guard with a `DatasetValidationError`. The guard only
  looked unreachable; the new test keeps it covered.
- Tests pinning the config loader's `corpus.include` handling: an
  explicit YAML null is treated exactly like an omitted `include`
  (an empty pattern tuple), matching the loader's existing branch.
- Tests pinning reachable error paths in metadata validation and the
  dataset bundle workflow: a non-string key in nested `Document`
  metadata raises `CorpusValidationError`, and an `OSError` while
  inspecting a dataset bundle directory or reading its manifest is
  converted to `DatasetValidationError`.
- Tests pinning validation paths across shipped modules:
  `KeywordRetriever.index_size_bytes` follows the index lifecycle
  (None before indexing, 0 for an empty index, a deterministic
  positive size afterwards); `load_config` reports an unknown
  built-in retriever type together with its hint;
  `context_precision` / `context_recall` reject a non-collection
  `relevant_ids`; and `load_dataset_draft` rejects a dataset
  manifest larger than the 1 MiB safety limit before parsing it.
- Tests pinning `evaluate_quality_gates` reference and regression
  paths: gates referencing a missing cutoff, a missing metric at an
  existing cutoff, a candidate-only retriever (drop gates), or a
  latency metric the baseline lacks all raise `ConfigurationError`;
  a latency absolute regression beyond its threshold fails with the
  hand-calculated regression amount; and a drop that stays within
  the comparison tolerance counts as zero regression.
- Tests pinning `inspect_dataset` argument validation and skip paths:
  non-dataset input and invalid integer limits are rejected, the
  relevance-concentration check is skipped below the minimum query
  count while the maximum share is still reported, and the verbatim
  check is skipped for chunk-level datasets supplied without chunks
  and for queries shorter than the configured minimum length.
- Tests pinning `BootstrapDelta` field validation (non-empty names,
  positive-or-None cutoff, positive resamples, boolean significance)
  and the bootstrap percentile path when a quantile position lands
  exactly on a resample mean.
- Python 3.14 support: the full test suite, lint, and type checks pass
  on CPython 3.14, the CI matrix covers it on all three operating
  systems, and the package classifiers declare it. Packaging tests pin
  the CI matrix, the declared classifiers, and the technical design
  document's version list to the same set so they cannot drift apart.
- Chunk-level precomputed evaluation: `evaluate_results()` now accepts a
  chunk-level `EvaluationDataset` and matches retrieved chunk IDs directly
  against its chunk-level grades, so rankings produced by an external
  chunk search system can be scored without the built-in retrievers. The
  dataset's relevance level is recorded in the manifest and run ID;
  document-level run IDs are unchanged. Fused evaluation through
  `evaluate_fused_results()` works at chunk level the same way and is
  now pinned by hand-calculated tests.
- Executable example: `examples/chunk_rankings.py` loads a chunk-level
  dataset (`examples/chunked-qrels.jsonl`), scores two external
  systems' chunk rankings with `evaluate_results()`, and fuses them
  with `evaluate_fused_results()`; the example runs as an integration
  test so it cannot drift from the public API.
- Executable example: `examples/standard_loaders.py` loads miniature
  MS MARCO (`examples/msmarco-mini/`) and Natural Questions
  (`examples/nq-mini.jsonl`) fixtures with `load_msmarco_dataset()`
  and `load_natural_questions_dataset()` and evaluates both.
- Executable example: `examples/comparison_statistics.py` compares two
  precomputed runs with `compare_runs()`, attaches a bootstrap
  confidence interval to the recall@1 delta with
  `bootstrap_metric_delta()`, and saves the standalone HTML diff report.
- Executable example: `examples/checkpoint_resume.py` simulates a crash
  during a checkpointed evaluation and resumes with
  `run_with_checkpoint()`, running only the queries missing from the
  checkpoint before scoring the collected rankings.
- Executable example: `examples/benchmark_loaders.py` loads a miniature
  BEIR-format dataset (`examples/beir-mini/`) with `load_beir_dataset()`,
  evaluates the keyword and BM25 strategies on it, and fuses the two
  rankings with `evaluate_fused_results()`; the example runs as an
  integration test so it cannot drift from the public API.
- Executable example: `examples/dataset_authoring.py` walks the v0.2
  dataset-authoring workflow end to end: deterministic synthetic
  generation behind the provider boundary, bundle persistence, the
  persisted review workflow (review completion never rewrites the
  synthetic origin), finalization, dataset inspection, and evaluation;
  the example runs as an integration test so it cannot drift from the
  public API.
- Documentation: a dataset authoring guide (`docs/dataset-authoring.md`,
  in the site navigation and the sdist) covering the draft lifecycle,
  provenance and reliability semantics, the persisted review workflow
  and its CLI, the inspection diagnostics, and the synthetic
  generation trust rules.
- CLI `--version`: `retrieval-lab --version` prints the installed
  package version and exits without running an evaluation.
- Run diff report: `RunComparison.to_html()` / `save_html(path)` (and
  `comparison_html()` in `retrieval_lab.reporting`) render a standalone
  escaped HTML report of a two-run comparison, with comparability
  differences, aggregate metric changes, and per-query metric changes
  classified as improved, regressed, or unchanged.
- Evaluation checkpoints: `EvaluationCheckpoint` records each query's
  ranking to a fingerprint-pinned JSONL file (flushed and fsynced per
  record, torn final lines from a crash are dropped on reopen), and
  `run_with_checkpoint()` resumes a large evaluation by running only
  the queries still missing.
- Benchmark loader: `load_beir_dataset()` reads a BEIR-format
  directory (`corpus.jsonl`, `queries.jsonl`, `qrels/<split>.tsv`)
  from disk into a `BenchmarkDataset` of native documents and an
  `EvaluationDataset` with graded relevance; queries without positive
  judgments in the split are reported as `excluded_query_ids`.
- Benchmark loaders: `load_msmarco_dataset()` reads an MS MARCO
  passage-ranking directory (`collection.tsv`, `queries.<split>.tsv`,
  `qrels.<split>.tsv` in TREC format), and
  `load_natural_questions_dataset()` reads a simplified Natural
  Questions JSONL file, turning each example's page into a corpus
  document and its long-answer annotation into a grade-1 judgment;
  unjudged queries are reported as `excluded_query_ids`.
- RAG quality metrics: `faithfulness()`, `context_precision()`, and
  `context_recall()` compute the RAGAS-style formulas from
  caller-supplied claim assessments (`ClaimAssessment`) and relevance
  judgments, and `evaluate_rag_answer()` bundles them into a
  `RagEvaluation` record per query.
- LLM-as-judge support: `judge_answer()` and `judge_answer_with_panel()`
  run caller-controlled judges over generated answers with a validated
  prompt template (`JudgePromptTemplate`, `DEFAULT_JUDGE_PROMPT_TEMPLATE`),
  multi-judge panels (`PanelJudgment` with mean/spread and token/cost
  totals), and per-judge usage recording (`JudgeUsage`). No provider
  client is bundled; judges return typed `JudgeVerdict` records.
- Comparison statistics: `bootstrap_metric_delta()` resamples the paired
  per-query deltas of a `MetricComparison` and returns a `BootstrapDelta`
  with a percentile bootstrap confidence interval, a two-sided bootstrap
  p-value, and a significance flag, all deterministic under a caller seed.
- Dataset inspection foundation: `inspect_dataset()` validates an evaluation
  dataset against a corpus and returns a typed `DatasetInspectionReport` with
  stable issue codes (v0.2).
- Dataset authoring models with explicit provenance: `DatasetDraft`,
  `DraftQuery`, and `DatasetProvenance` track origin and review status for
  datasets that are still being prepared (v0.2).
- Provider-independent synthetic dataset generation boundary:
  `generate_synthetic_draft()` produces explicitly experimental, unreviewed
  drafts from a caller-supplied generator, with `mark_draft_in_review()` and
  `mark_draft_reviewed()` driving the human review states (v0.2).
- Dataset review workflow: draft persistence, per-query review decisions,
  draft status reporting, and bundle finalization, exposed through the public
  API and thin `dataset` CLI commands (v0.2).
- Reusable public demo API: `compare_retrievers_for_query()` and
  `retrieval_metric_explanations()` provide typed, presentation-ready demo
  results, with a Streamlit example built on top of them (v0.3).
- Deterministic answer evaluation: `evaluate_answer()` and
  `evaluate_answers()` score generated answers with `exact_match` and
  `token_f1`, and a provider-independent generation boundary
  (`CallableGenerator`) supplies answers without provider dependencies (v0.4).

### Fixed

- Removed an unreachable empty-path check in the application layer and
  made `DenseRetriever.search` fail closed with a
  `RetrieverContractError` when an indexed state has no recorded
  dimension, instead of silently returning no results.
- Restored `ruff check` and `ruff format` compliance on `main` after the
  v0.4 changes landed, so the CI quality job is green again (#29).
- Chunk-level precomputed and fused runs are comparable again:
  `evaluate_results()` and `evaluate_fused_results()` now record a
  `chunk_hash` in the manifest — a caller-supplied `chunk_hash` value, or
  a deterministic hash of the dataset's chunk ID set when omitted — so
  chunk-level runs satisfy the strict comparability contract instead of
  always raising `IncomparableRunError`. A derived hash certifies the
  dataset's chunk ID set only, not a chunking configuration.
  Document-level run IDs are unchanged.

## [0.1.0rc1] - 2026-08-10

### Added

- Initial product, API, evaluation, and architecture specifications.
- Packaging, quality-tool, and continuous-integration foundations.
- First deterministic keyword-evaluation vertical slice.
- Strict TXT, Markdown, corpus JSONL, and graded evaluation JSONL loading.
- Dataset-to-corpus validation for document and chunk relevance.
- Evaluation of precomputed document rankings through the public Python API.
- Dependency-free deterministic BM25 with replaceable tokenization.
- Optional exact dense retrieval with typed embedding backends, lazy model loading,
  and reproducible model settings.
- Shared six-metric evaluation engine and canonical dataset hashing.
- Search and build latency statistics, reproducibility runtime metadata, and a
  validated default evaluation seed.
- Immutable typed configuration models, strict schema-versioned YAML loading,
  and `EvaluationRunner.from_config()` with safe relative-path resolution.
- Synchronous `CallableRetriever`, `RetrievedItem`, and corpus-free
  `evaluate_retrievers()` support for existing search APIs and vector databases.
- Provider-independent asynchronous retrieval adapters and corpus-free
  `evaluate_async_retrievers()` with bounded concurrency and cancellation-safe
  execution.
- Safe schema-versioned result reload, atomic JSON/CSV/HTML persistence, and
  standalone dependency-free reports with formula and HTML injection protection.
- Deterministic typed comparison of saved runs with complete comparability
  diagnostics and aggregate/query-level metric deltas.
- Typed absolute and baseline-relative quality-gate evaluation with immutable
  result attachment and validated JSON round-tripping.
- Thin standard-library CLI and typed application services for safe project
  initialization, input validation, configured runs, and report persistence.
- Added thin `inspect`, `compare`, and `gate` CLI commands with deterministic
  text/strict JSON output, query evidence inspection, and stable exit codes.
- Added offline saved-run regression fixtures, a public GitHub Actions gate
  example, active CI gate assertions, and wheel/optional-install smoke checks.
- Added an offline Japanese tutorial corpus, executable Python examples, FAQ,
  and a reproducible BM25 notebook with deterministic validation.
- Added a deterministic cold/warm local benchmark harness; synthetic benchmark
  measurements are validation fixtures, not claims about production performance.
- Added release-candidate package metadata, a strict MkDocs site, and offline
  wheel/sdist validation workflows.

### Migration notes

- Result `schema_version` remains `1` during pre-release development. New
  runner-produced results include per-retriever `latency` and per-query search
  timing/warnings, plus runtime-only manifest metadata. Consumers should ignore
  unknown result fields and continue accepting older results without latency.
