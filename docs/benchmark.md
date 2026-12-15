# Local benchmark harness

`benchmarks.run` is a small development harness for checking the Retrieval Lab
runner locally. It generates a deterministic synthetic document corpus and
graded document-level qrels in memory, then evaluates `keyword` and `bm25`
under the same conditions. It does not call a service, download a model, or
require network access.

## Method

The harness uses a fixed dataset identity (`retrieval-lab.synthetic`, version
`1`) and a seed. The small tier contains a bounded corpus and query set; the
medium tier is larger but uses the same generator and remains practical on a
developer machine. Each query has one graded relevant document. This ground
truth is synthetic and is not a quality claim about a real collection.

Both phases run in the same Python process and use the same temporary cache:

- `cold` starts with an empty cache and records cache misses/rebuild time.
- `warm` runs immediately afterwards and records cache hits.

The harness checks that both phases produce the same deterministic `run_id` and
aggregate metrics. Runtime timings, timestamps, and cache status are report
observations only; they are not inserted into the Retrieval Lab run identity or
comparison contract.

## Run it

From the repository root:

```console
uv run python -m benchmarks.run --size small --output /tmp/retrieval-lab-small.json
uv run python -m benchmarks.run --size medium --output /tmp/retrieval-lab-medium.json
```

Optional controls are `--seed`, `--top-k 1,3,5`, and `--repetitions 1`.
The current v0.1 runner is intentionally single-run, so repetitions other than
one are rejected rather than silently approximated.

The report is written with a same-directory temporary file, flush, `fsync`, and
atomic replacement. Existing output symlinks and symlinked path components are
rejected. The JSON writer rejects non-finite numbers and the report loader
rejects duplicate keys and `NaN`/`Infinity` constants.

## Report shape

The versioned report contains:

- benchmark dataset ID/version, tier, seed, corpus/query counts, retrievers,
  top-k, relevance level, and repetitions;
- OS system/release/machine, CPU architecture/description, Python version, and
  the installed Retrieval Lab version;
- UTC start/finish timestamps and wall-clock duration;
- cold and warm run IDs, aggregate metric maps, existing per-retriever latency
  statistics, index sizes when available, and a sanitized cache-event summary;
- explicit equality checks for cold/warm run IDs and metrics.

Query text, document text, retrieved IDs, cache paths, absolute paths, user or
host names, environment values, and secrets are intentionally omitted. The
runtime `build_ms` values are copied from the existing result manifest, while
the aggregate metric and latency maps come from the existing
`EvaluationResult`.

## Reading results

Use the cache status and build timing to distinguish setup work from search
latency. A warm run is not a claim about a production cache: it only describes
the second phase in this one process. Compare runs only when the deterministic
dataset and evaluation settings are compatible.

Search p95 is a nearest-rank estimate. Small query samples can make p95
unstable; the existing latency warning is preserved in each retriever's
latency record. Do not use this synthetic harness to publish throughput,
tail-latency, hardware, or production-quality claims. CPU, OS, Python version,
cache state, and workload size all affect observations.

## Evaluating a downloaded benchmark collection

The harness above uses a synthetic collection generated in memory. To
evaluate a real benchmark layout you have downloaded yourself, use the
offline loaders instead: `load_beir_dataset()` reads a BEIR directory,
`load_msmarco_dataset()` reads an MS MARCO passage-ranking directory,
and `load_natural_questions_dataset()` reads a simplified Natural
Questions JSONL file. Each returns a `BenchmarkDataset` whose graded
relevance feeds `EvaluationRunner.from_dataset`; queries without a
positive judgment in the split are reported as `excluded_query_ids`
rather than silently scored. The loaders never download anything.
`examples/benchmark_loaders.py` is an executable miniature of the BEIR
path, and the tutorial covers the loaders together with fusion of
precomputed rankings, evaluation checkpoints, and comparison
statistics.

The same loaders are reachable from a YAML configuration, so the CLI
can run a downloaded benchmark directly: set `dataset.format` to
`beir`, `msmarco`, or `natural_questions` and point `dataset.path` at
the dataset directory (BEIR / MS MARCO) or the JSONL file (Natural
Questions). `dataset.split` selects the split for BEIR (default
`test`) and MS MARCO (default `train`). The benchmark loaders provide
the corpus, so `corpus.path` and `corpus.include` must not be set;
only the `corpus.chunker` settings still apply. Excluded query IDs are
recorded in the run manifest as `excluded_query_ids`; from Python,
pass a loaded `BenchmarkDataset`'s `excluded_query_ids` to
`EvaluationRunner.from_dataset` for the same recording.
Ready-to-run configurations ship for all three formats:
`examples/beir-config.yaml` against the bundled `examples/beir-mini`
dataset, `examples/msmarco-config.yaml` against
`examples/msmarco-mini`, and `examples/natural-questions-config.yaml`
against `examples/nq-mini.jsonl`. Natural Questions has no split, so
its configuration omits `dataset.split`.

## Constraints

This is an offline smoke benchmark, not a load generator. It exercises only
the public Python API and the dependency-free keyword/BM25 implementations.
Dense model downloads, external retrievers, concurrency, repeated-run
statistics, and production corpora require a separately designed experiment.
