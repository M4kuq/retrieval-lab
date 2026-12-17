"""Keep repository examples and tutorial artifacts executable contracts."""

import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from retrieval_lab import (
    DatasetInspectionIssue,
    EvaluationRunner,
    KeywordRetriever,
    compare_runs,
    evaluate_results,
    load_beir_dataset,
    load_msmarco_dataset,
    load_natural_questions_dataset,
    load_result,
)
from retrieval_lab.cli.app import main


def test_file_input_example_runs_without_network_access() -> None:
    namespace = runpy.run_path("examples/from_files.py")

    assert namespace["result"].metrics["bm25"].recall_at(1) == 1.0


def test_beir_config_example_runs_the_bundled_dataset() -> None:
    root = Path(__file__).parents[2]
    benchmark = load_beir_dataset(root / "examples" / "beir-mini")

    result = EvaluationRunner.from_config(root / "examples" / "beir-config.yaml").run()
    direct = EvaluationRunner.from_dataset(
        documents=benchmark.documents,
        dataset=benchmark.dataset,
        retrievers=[KeywordRetriever()],
        top_k=[1, 3, 5, 10],
    ).run()

    assert result.manifest["excluded_query_ids"] == ["q3"]
    assert result.metrics["keyword"] == direct.metrics["keyword"]


def test_msmarco_config_example_runs_the_bundled_dataset() -> None:
    root = Path(__file__).parents[2]
    benchmark = load_msmarco_dataset(root / "examples" / "msmarco-mini")

    result = EvaluationRunner.from_config(
        root / "examples" / "msmarco-config.yaml"
    ).run()
    direct = EvaluationRunner.from_dataset(
        documents=benchmark.documents,
        dataset=benchmark.dataset,
        retrievers=[KeywordRetriever()],
        top_k=[1, 3, 5, 10],
    ).run()

    assert result.manifest["excluded_query_ids"] == ["q3"]
    assert set(result.metrics) == {"keyword", "bm25"}
    assert result.metrics["keyword"] == direct.metrics["keyword"]


def test_natural_questions_config_example_runs_the_bundled_dataset() -> None:
    root = Path(__file__).parents[2]
    benchmark = load_natural_questions_dataset(root / "examples" / "nq-mini.jsonl")

    result = EvaluationRunner.from_config(
        root / "examples" / "natural-questions-config.yaml"
    ).run()
    direct = EvaluationRunner.from_dataset(
        documents=benchmark.documents,
        dataset=benchmark.dataset,
        retrievers=[KeywordRetriever()],
        top_k=[1, 3, 5, 10],
    ).run()

    assert result.manifest["excluded_query_ids"] == ["103"]
    assert set(result.metrics) == {"keyword", "bm25"}
    assert result.metrics["keyword"] == direct.metrics["keyword"]


@pytest.mark.parametrize(
    "config_name",
    ["beir-config.yaml", "msmarco-config.yaml", "natural-questions-config.yaml"],
)
def test_benchmark_config_examples_run_through_the_cli_without_a_format_flag(
    config_name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = Path(__file__).parents[2]
    output_dir = tmp_path / "reports"

    status = main(
        [
            "run",
            "--config",
            str(root / "examples" / config_name),
            "--output-dir",
            str(output_dir),
        ]
    )

    assert status == 0
    assert "Evaluation complete (result.json)" in capsys.readouterr().out
    assert (output_dir / "result.json").exists()


def test_readme_result_report_example_runs_without_network_access(
    tmp_path: Path,
) -> None:
    namespace = runpy.run_path("examples/from_files.py")
    result = namespace["result"]
    result_path = tmp_path / "artifacts" / "result.json"
    result.save_json(result_path)
    loaded = load_result(result_path)
    loaded.save_csv(tmp_path / "artifacts" / "reports")
    loaded.save_html(tmp_path / "artifacts" / "reports" / "report.html")

    assert loaded.run_id == result.run_id
    assert "run_id:" in loaded.summary()
    assert (tmp_path / "artifacts" / "reports" / "summary.csv").exists()
    assert (tmp_path / "artifacts" / "reports" / "per_query.csv").exists()


def test_japanese_python_examples_run_without_network_access() -> None:
    root = Path(__file__).parents[2]
    for relative_path in (
        "examples/api_quickstart.py",
        "examples/dense_hybrid_comparison.py",
        "examples/custom_callable.py",
        "examples/precomputed_ranking.py",
    ):
        namespace = runpy.run_path(str(root / relative_path))
        assert namespace["result"].schema_version == 1


def test_comparison_statistics_example_runs_without_network_access() -> None:
    namespace = runpy.run_path("examples/comparison_statistics.py")

    bootstrap = namespace["bootstrap"]
    assert bootstrap.observed_delta == 1.0
    assert (bootstrap.ci_lower, bootstrap.ci_upper) == (1.0, 1.0)
    assert bootstrap.significant is True
    assert namespace["comparison"].comparability.comparable is True


def test_standard_loaders_example_runs_without_network_access() -> None:
    namespace = runpy.run_path("examples/standard_loaders.py")

    msmarco = namespace["msmarco"]
    assert msmarco.excluded_query_ids == ("q3",)
    assert msmarco.dataset.relevance_grades_by_query["q1"] == {"p1": 2, "p2": 1}
    assert namespace["result"].metrics["bm25"].recall_at(3) == 1.0
    natural_questions = namespace["natural_questions"]
    assert natural_questions.excluded_query_ids == ("103",)
    assert natural_questions.dataset.relevance_grades_by_query["101"] == {"101": 1}
    assert namespace["nq_result"].metrics["bm25"].recall_at(1) == 1.0


def test_chunk_rankings_example_runs_without_network_access() -> None:
    namespace = runpy.run_path("examples/chunk_rankings.py")

    assert namespace["dataset"].relevance_level == "chunk"
    assert namespace["vector"].metrics["vector"].recall_at(3) == 1.0
    fused = namespace["fused"]
    assert fused.manifest["relevance_level"] == "chunk"
    assert fused.manifest["fusion"] == {"rrf_k": 60, "sources": ["keyword", "vector"]}
    # Neither fused order equals a source order: q1 fuses to
    # (doc-refund#0, doc-refund#1, doc-shipping#0) although vector put
    # doc-refund#1 first and keyword returned only doc-refund#0.
    fused_by_query = {
        evaluation.query_id: evaluation.retrieved_ids
        for evaluation in fused.query_results["hybrid"]
    }
    assert fused_by_query == {
        "q1": ("doc-refund#0", "doc-refund#1", "doc-shipping#0"),
        "q2": ("doc-cache#2", "doc-cache#0", "doc-cache#1"),
    }


def test_chunk_rankings_example_outputs_are_comparable() -> None:
    namespace = runpy.run_path("examples/chunk_rankings.py")

    vector = namespace["vector"]
    keyword = namespace["keyword"]
    fused = namespace["fused"]
    chunk_hash = vector.manifest["chunk_hash"]
    assert isinstance(chunk_hash, str) and chunk_hash
    assert keyword.manifest["chunk_hash"] == chunk_hash
    assert fused.manifest["chunk_hash"] == chunk_hash
    for result in (vector, keyword, fused):
        assert compare_runs(result, result).comparability.comparable is True

    # A regression pair over the example fixture: the "vector" system
    # re-evaluated from the other system's rankings diffs cleanly.
    rerun = evaluate_results(
        dataset=namespace["dataset"],
        retrieved_results=namespace["keyword_rankings"],
        top_k=(1, 3),
        name="vector",
    )
    comparison = compare_runs(vector, rerun)
    assert comparison.comparability.comparable is True
    assert set(comparison.comparisons) == {"vector"}


def test_dataset_authoring_example_runs_without_network_access() -> None:
    namespace = runpy.run_path("examples/dataset_authoring.py")

    initial = namespace["initial_status"]
    assert initial.origin == "synthetic"
    assert initial.review_status == "unreviewed"
    assert initial.reliability == "experimental"
    assert initial.query_count == 5
    in_review = namespace["in_review_status"]
    assert in_review.review_status == "in_review"
    assert in_review.origin == "synthetic"
    assert in_review.reliability == "experimental"
    # Completing review flips the review state and reliability label but
    # never rewrites the synthetic origin.
    reviewed = namespace["reviewed_status"]
    assert reviewed.review_status == "reviewed"
    assert reviewed.origin == "synthetic"
    assert reviewed.reliability == "reviewed"
    # final_status is reloaded from the saved bundle, so it pins the
    # provenance that actually reached disk.
    final = namespace["final_status"]
    assert final.query_count == 5
    assert final.review_status == "reviewed"
    assert final.origin == "synthetic"
    assert final.reliability == "reviewed"
    by_code: dict[str, list[DatasetInspectionIssue]] = {}
    for issue in namespace["report"].issues:
        by_code.setdefault(issue.code, []).append(issue)
    assert set(by_code) == {
        "duplicate_query_text",
        "relevance_concentration",
        "verbatim_query_in_relevant_text",
    }
    duplicate = by_code["duplicate_query_text"]
    assert len(duplicate) == 1
    assert duplicate[0].query_ids == ("sq-1", "sq-4")
    concentration = by_code["relevance_concentration"]
    assert len(concentration) == 1
    assert concentration[0].query_ids == ("sq-1", "sq-4", "sq-5")
    assert concentration[0].relevance_ids == ("d-refund",)
    verbatim = by_code["verbatim_query_in_relevant_text"]
    assert sorted(issue.query_ids[0] for issue in verbatim) == [
        "sq-1",
        "sq-2",
        "sq-3",
        "sq-4",
    ]
    assert namespace["result"].metrics["authored"].recall_at(1) == 1.0


def test_checkpoint_resume_example_runs_without_network_access() -> None:
    namespace = runpy.run_path("examples/checkpoint_resume.py")

    # The first pass crashes on q2, so the resume re-runs only q2 and q3.
    assert namespace["attempts"] == ["q1", "q2", "q2", "q3"]
    assert namespace["result"].metrics["checkpointed"].recall_at(1) == 1.0


def test_benchmark_loader_example_runs_without_network_access() -> None:
    namespace = runpy.run_path("examples/benchmark_loaders.py")

    assert namespace["result"].metrics["bm25"].recall_at(3) == 1.0
    # nDCG depends on the loaded grades (q1: d1=2, d3=1); flattening the
    # grades in the loader or the runner would change this value.
    bm25_q1 = next(
        evaluation
        for evaluation in namespace["result"].query_results["bm25"]
        if evaluation.query_id == "q1"
    )
    assert bm25_q1.metrics_by_cutoff[3]["ndcg"] == pytest.approx(0.58688267143572)
    fused = namespace["fused_result"]
    assert fused.manifest["fusion"] == {"rrf_k": 60, "sources": ["bm25", "keyword"]}
    assert fused.metrics["hybrid"].recall_at(3) == 1.0
    # The fused q1 order (d1, d2, d3) matches neither source: keyword
    # gives (d1, d3, d2) and BM25 gives (d2, d3, d1), so a fusion that
    # ignored either source would fail this assertion.
    fused_by_query = {
        evaluation.query_id: evaluation.retrieved_ids
        for evaluation in fused.query_results["hybrid"]
    }
    assert fused_by_query == {"q1": ("d1", "d2", "d3"), "q2": ("d4",)}


def test_japanese_yaml_is_executable_through_config_api() -> None:
    from retrieval_lab import EvaluationRunner, load_config

    root = Path(__file__).parents[2]
    config_path = root / "examples" / "japanese" / "retrieval-lab.yaml"
    config = load_config(config_path)
    result = EvaluationRunner.from_config(config).run()

    assert set(result.metrics) == {"keyword", "bm25"}
    assert result.manifest["config"]["dataset"]["path"] == "qrels.jsonl"


def test_tutorial_notebook_has_sections_and_executes_top_to_bottom(
    tmp_path: Path,
) -> None:
    root = Path(__file__).parents[2]
    notebook_path = root / "notebooks" / "japanese_bm25_tutorial.ipynb"
    payload = json.loads(notebook_path.read_text(encoding="utf-8"))
    validator_namespace = runpy.run_path(
        str(root / "tools" / "generate_tutorial_notebook.py")
    )
    validator_namespace["validate_notebook"](payload)

    copied_path = tmp_path / notebook_path.name
    copied_path.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    cells = payload["cells"]
    code_cells = [cell for cell in cells if cell["cell_type"] == "code"]
    assert len(code_cells) == 4

    try:
        import nbclient
        import nbformat
    except ImportError:
        namespace: dict[str, object] = {}
        for cell in code_cells:
            source = "".join(cell["source"])
            exec(compile(source, str(notebook_path), "exec"), namespace, namespace)
    else:
        executed = nbformat.read(copied_path, as_version=4)
        nbclient.NotebookClient(
            executed,
            timeout=120,
            kernel_name="python3",
            resources={"metadata": {"path": str(root)}},
        ).execute()


def test_tutorial_generator_check_command() -> None:
    root = Path(__file__).parents[2]
    completed = subprocess.run(
        [
            sys.executable,
            "tools/generate_tutorial_notebook.py",
            "notebooks/japanese_bm25_tutorial.ipynb",
            "--check",
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "valid tutorial notebook" in completed.stdout
