from __future__ import annotations

import argparse
import json
from importlib import metadata as importlib_metadata
from pathlib import Path

import pytest

import retrieval_lab.cli.app as cli_app
from retrieval_lab import (
    EvaluationResult,
    LatencyStats,
    QualityGateConfig,
    QueryEvaluation,
    RetrieverMetrics,
    evaluate_quality_gates,
    load_result,
)
from retrieval_lab.cli.app import main
from retrieval_lab.exceptions import (
    EvaluationError,
    OptionalDependencyError,
    RetrieverContractError,
)


def test_help_is_available(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["--help"])
    assert raised.value.code == 0
    assert "offline Retrieval Lab" in capsys.readouterr().out


def test_version_is_available(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["--version"])
    assert raised.value.code == 0
    expected = importlib_metadata.version("retrieval-lab-sdk")
    assert capsys.readouterr().out.strip() == f"retrieval-lab {expected}"


def test_version_falls_back_when_distribution_is_not_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(name: str) -> str:
        raise importlib_metadata.PackageNotFoundError(name)

    monkeypatch.setattr(cli_app.importlib_metadata, "version", missing)
    assert cli_app._distribution_version() == "0.1.0rc1"


def test_init_validate_and_run_commands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project = tmp_path / "日本語プロジェクト"
    assert main(["init", str(project)]) == 0
    assert "Initialized project" in capsys.readouterr().out

    config = project / "retrieval-lab.yaml"
    assert main(["validate", "--config", str(config)]) == 0
    assert "Configuration valid" in capsys.readouterr().out

    assert main(["validate", "--config", str(config), "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {
        "command": "validate",
        "document_count": 1,
        "query_count": 1,
        "retrievers": ["keyword", "bm25"],
    }
    assert captured.err == ""

    output_dir = project / "artifacts"
    assert (
        main(
            [
                "run",
                "-c",
                str(config),
                "-o",
                str(output_dir),
                "-f",
                "json",
                "-f",
                "csv",
            ]
        )
        == 0
    )
    captured = capsys.readouterr()
    assert "Evaluation complete" in captured.out
    assert captured.err == ""
    assert (output_dir / "result.json").exists()
    assert (output_dir / "summary.csv").exists()
    assert (output_dir / "per_query.csv").exists()
    assert not (output_dir / "report.html").exists()


def test_cli_input_errors_are_short_and_do_not_expose_paths(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret_path = tmp_path / "secret-token-config.yaml"
    status = main(["validate", "-c", str(secret_path)])
    captured = capsys.readouterr()

    assert status == 2
    assert captured.out == ""
    assert "configuration or input error" in captured.err
    assert str(tmp_path) not in captured.err
    assert "Traceback" not in captured.err


def test_cli_rejects_unknown_command_and_format() -> None:
    with pytest.raises(SystemExit) as unknown:
        main(["unknown"])
    assert unknown.value.code == 2
    with pytest.raises(SystemExit) as bad_format:
        main(["run", "-c", "config.yaml", "-f", "pdf"])
    assert bad_format.value.code == 2


def test_inspect_compare_and_gate_exit_codes_and_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project = tmp_path / "project"
    assert main(["init", str(project)]) == 0
    capsys.readouterr()
    config = project / "retrieval-lab.yaml"
    assert main(["run", "-c", str(config), "-f", "json"]) == 0
    capsys.readouterr()
    result = project / "reports/result.json"

    assert main(["inspect", str(result), "--query-id", "q-example", "--json"]) == 0
    inspect_payload = json.loads(capsys.readouterr().out)
    assert inspect_payload["command"] == "inspect"
    assert inspect_payload["query"]["query_id"] == "q-example"
    assert inspect_payload["query"]["evidence"][0]["retrieved_ids_by_cutoff"]

    assert main(["inspect", str(result), "--query-id", "q-example"]) == 0
    inspect_text = capsys.readouterr().out
    assert "query_evidence: q-example" in inspect_text
    assert "retrieved_ids:" in inspect_text
    assert "retrieved_ids@1:" in inspect_text

    assert main(["compare", str(result), str(result), "--json"]) == 0
    compare_payload = json.loads(capsys.readouterr().out)
    assert compare_payload["command"] == "compare"
    assert compare_payload["metrics"]

    assert main(["compare", str(result), str(result)]) == 0
    compare_text = capsys.readouterr().out
    assert "baseline_run_id:" in compare_text
    assert "direction=lower_is_better" in compare_text

    assert main(["gate", "-c", str(config), str(result), "--json"]) == 0
    gate_payload = json.loads(capsys.readouterr().out)
    assert gate_payload["command"] == "gate"
    assert gate_payload["passed"] is True

    assert main(["inspect", str(result), "--query-id", "missing"]) == 2
    error = capsys.readouterr()
    assert error.out == ""
    assert "Traceback" not in error.err


def test_compare_human_output_reports_experimental_differences(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    assert main(["init", str(first)]) == 0
    capsys.readouterr()
    assert main(["init", str(second)]) == 0
    capsys.readouterr()
    assert main(["run", "-c", str(first / "retrieval-lab.yaml"), "-f", "json"]) == 0
    capsys.readouterr()
    assert main(["run", "-c", str(second / "retrieval-lab.yaml"), "-f", "json"]) == 0
    capsys.readouterr()

    assert (
        main(
            [
                "compare",
                str(first / "reports/result.json"),
                str(second / "reports/result.json"),
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "experimental_difference: runtime:" in output


def test_compare_json_omits_experimental_manifest_values(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project = tmp_path / "project"
    assert main(["init", str(project)]) == 0
    capsys.readouterr()
    config = project / "retrieval-lab.yaml"
    assert main(["run", "-c", str(config), "-f", "json"]) == 0
    capsys.readouterr()

    source = project / "reports/result.json"
    baseline_payload = json.loads(source.read_text(encoding="utf-8"))
    candidate_payload = json.loads(source.read_text(encoding="utf-8"))
    baseline_payload["run"]["manifest"]["config"] = {
        "path": "/private/baseline",
        "token": "token-value-baseline",
    }
    candidate_payload["run"]["manifest"]["config"] = {
        "path": "/private/candidate",
        "token": "token-value-candidate",
    }
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    baseline.write_text(
        json.dumps(baseline_payload, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    candidate.write_text(
        json.dumps(candidate_payload, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )

    assert main(["compare", str(baseline), str(candidate), "--json"]) == 0
    output = capsys.readouterr().out
    payload = json.loads(output)
    rows = payload["variable_differences"]
    assert rows
    assert all(set(row) == {"field", "reason"} for row in rows)
    assert any(row["field"] == "config" for row in rows)
    for sensitive in (
        "/private/baseline",
        "/private/candidate",
        "token-value-baseline",
        "token-value-candidate",
    ):
        assert sensitive not in output


def test_gate_failure_is_exit_one_and_debug_is_opt_in(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = tmp_path / "project"
    assert main(["init", str(project)]) == 0
    capsys.readouterr()
    config = project / "retrieval-lab.yaml"
    failing_gate = (
        "quality_gates:\n  - retriever: bm25\n    metric: recall@1\n    min_value: 2.0"
    )
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "quality_gates: []",
            failing_gate,
        ),
        encoding="utf-8",
    )
    assert main(["run", "-c", str(config), "-f", "json"]) == 0
    capsys.readouterr()
    result = project / "reports/result.json"

    drop_config = config.read_text(encoding="utf-8").replace(
        "min_value: 2.0", "max_absolute_drop: 0.1"
    )
    config.write_text(drop_config, encoding="utf-8")
    assert main(["gate", "-c", str(config), str(result)]) == 2
    capsys.readouterr()
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "max_absolute_drop: 0.1", "min_value: 2.0"
        ),
        encoding="utf-8",
    )

    assert main(["gate", "-c", str(config), str(result)]) == 1
    failure = capsys.readouterr()
    assert "FAIL" in failure.out
    assert failure.err == ""

    def crash(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr("retrieval_lab.cli.app.inspect_result", crash)
    assert main(["inspect", str(result)]) == 3
    normal = capsys.readouterr()
    assert "Traceback" not in normal.err
    assert main(["inspect", str(result), "--debug"]) == 3
    debug = capsys.readouterr()
    assert "Traceback" in debug.err


def test_gate_accepts_embedded_candidate_configuration(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project = tmp_path / "project"
    assert main(["init", str(project)]) == 0
    capsys.readouterr()
    config = project / "retrieval-lab.yaml"
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "quality_gates: []",
            "quality_gates:\n  - retriever: bm25\n    metric: recall@1\n"
            "    min_value: 0.0",
        ),
        encoding="utf-8",
    )
    assert main(["run", "-c", str(config), "-f", "json"]) == 0
    capsys.readouterr()
    result = project / "reports/result.json"

    assert main(["gate", str(result), "--baseline", str(result)]) == 0
    assert "PASS" in capsys.readouterr().out

    payload = json.loads(result.read_text(encoding="utf-8"))
    payload["run"]["manifest"]["config"]["quality_gates"] = []
    result.write_text(json.dumps(payload), encoding="utf-8")
    assert main(["gate", str(result)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "retrieval-lab: configuration or input error\n"


def test_compare_incomparable_and_malformed_inputs_return_two(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project = tmp_path / "project"
    assert main(["init", str(project)]) == 0
    capsys.readouterr()
    result = project / "missing.json"
    assert main(["compare", str(result), str(result)]) == 2
    error = capsys.readouterr()
    assert "Traceback" not in error.err

    malformed = project / "malformed.json"
    malformed.write_text("{not-json", encoding="utf-8")
    assert main(["inspect", str(malformed)]) == 2
    malformed_error = capsys.readouterr()
    assert malformed_error.out == ""
    assert "Traceback" not in malformed_error.err

    unknown_schema = project / "unknown-schema.json"
    unknown_schema.write_text('{"schema_version": 99}\n', encoding="utf-8")
    assert main(["inspect", str(unknown_schema)]) == 2
    schema_error = capsys.readouterr()
    assert schema_error.out == ""
    assert "Traceback" not in schema_error.err

    second = tmp_path / "second"
    assert main(["init", str(second)]) == 0
    capsys.readouterr()
    second_config = second / "retrieval-lab.yaml"
    second_config.write_text(
        second_config.read_text(encoding="utf-8").replace(
            "top_k: [1, 3]", "top_k: [1]"
        ),
        encoding="utf-8",
    )
    assert main(["run", "-c", str(second_config), "-f", "json"]) == 0
    capsys.readouterr()

    first = tmp_path / "first"
    assert main(["init", str(first)]) == 0
    capsys.readouterr()
    assert main(["run", "-c", str(first / "retrieval-lab.yaml"), "-f", "json"]) == 0
    capsys.readouterr()
    assert (
        main(
            [
                "compare",
                str(first / "reports/result.json"),
                str(second / "reports/result.json"),
            ]
        )
        == 2
    )
    incomparable = capsys.readouterr()
    assert "Traceback" not in incomparable.err


def test_cli_default_run_writes_loadable_canonical_reports(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project = tmp_path / "project"
    assert main(["init", str(project)]) == 0
    capsys.readouterr()

    assert main(["run", "-c", str(project / "retrieval-lab.yaml")]) == 0
    captured = capsys.readouterr()

    result = load_result(project / "reports/result.json")
    assert result.schema_version == 1
    assert tuple(result.metrics) == ("bm25", "keyword")
    assert (project / "reports/summary.csv").is_file()
    assert (project / "reports/per_query.csv").is_file()
    assert (project / "reports/report.html").is_file()
    assert "result.json" in captured.out
    assert captured.err == ""


def test_run_command_json_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project = tmp_path / "project"
    assert main(["init", str(project)]) == 0
    capsys.readouterr()

    config = project / "retrieval-lab.yaml"
    csv_dir = project / "csv-artifacts"
    assert (
        main(
            [
                "run",
                "-c",
                str(config),
                "-o",
                str(csv_dir),
                "-f",
                "csv",
                "--json",
            ]
        )
        == 0
    )
    captured = capsys.readouterr()
    csv_payload = json.loads(captured.out)
    assert csv_payload["command"] == "run"
    assert csv_payload["files"] == ["summary.csv", "per_query.csv"]
    assert csv_payload["formats"] == ["csv"]
    assert isinstance(csv_payload["run_id"], str) and csv_payload["run_id"]
    assert not (csv_dir / "result.json").exists()
    assert captured.err == ""
    assert str(tmp_path) not in captured.out

    output_dir = project / "artifacts"
    assert (
        main(
            [
                "run",
                "-c",
                str(config),
                "-o",
                str(output_dir),
                "-f",
                "json",
                "--json",
            ]
        )
        == 0
    )
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {
        "command": "run",
        "files": ["result.json"],
        "formats": ["json"],
        "run_id": load_result(output_dir / "result.json").run_id,
    }
    assert captured.err == ""
    assert str(tmp_path) not in captured.out


def test_init_command_json_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project = tmp_path / "project"
    assert main(["init", str(project), "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {
        "command": "init",
        "files": ["retrieval-lab.yaml", "corpus/example.md", "evaluation.jsonl"],
    }
    assert (project / "corpus/example.md").is_file()
    assert captured.err == ""
    assert str(tmp_path) not in captured.out

    assert main(["init", str(project), "--json"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "retrieval-lab: configuration or input error\n"

    assert main(["init", str(project), "--force", "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {
        "command": "init",
        "files": ["retrieval-lab.yaml", "corpus/example.md", "evaluation.jsonl"],
    }
    assert captured.err == ""
    assert str(tmp_path) not in captured.out


def test_run_command_json_output_failure_stays_empty_on_stdout(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = tmp_path / "private-config.yaml"
    config.write_text("not: [valid", encoding="utf-8")

    assert main(["run", "-c", str(config), "--json"]) == 2
    captured = capsys.readouterr()

    assert captured.out == ""
    assert captured.err == "retrieval-lab: configuration or input error\n"
    assert str(config) not in captured.err


def test_cli_malformed_config_is_exit_two_without_details(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = tmp_path / "private-config.yaml"
    config.write_text("not: [valid", encoding="utf-8")

    assert main(["validate", "-c", str(config)]) == 2
    captured = capsys.readouterr()

    assert captured.out == ""
    assert captured.err == "retrieval-lab: configuration or input error\n"
    assert str(config) not in captured.err

    assert main(["validate", "-c", str(config), "--json"]) == 2
    captured = capsys.readouterr()

    assert captured.out == ""
    assert captured.err == "retrieval-lab: configuration or input error\n"
    assert str(config) not in captured.err


def test_cli_unexpected_runtime_error_is_exit_three_without_traceback(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*args: object, **kwargs: object) -> object:
        raise RuntimeError("secret runtime detail")

    monkeypatch.setattr(cli_app, "run_configured_experiment", fail)

    status = main(["run", "-c", str(tmp_path / "config.yaml")])
    captured = capsys.readouterr()

    assert status == 3
    assert captured.out == ""
    assert captured.err == "retrieval-lab: unexpected runtime error\n"
    assert "secret" not in captured.err
    assert "Traceback" not in captured.err

    status = main(["run", "-c", str(tmp_path / "config.yaml"), "--debug"])
    debug = capsys.readouterr()
    assert status == 3
    assert "Traceback" in debug.err


@pytest.mark.parametrize(
    "error",
    [
        OptionalDependencyError("missing optional dependency"),
        EvaluationError("evaluation failed"),
        RetrieverContractError("retriever failed"),
    ],
)
def test_cli_known_run_failures_are_exit_three(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    def fail(*args: object, **kwargs: object) -> object:
        raise error

    monkeypatch.setattr(cli_app, "run_configured_experiment", fail)

    assert main(["run", "-c", str(tmp_path / "config.yaml")]) == 3
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "retrieval-lab: evaluation error\n"


def test_cli_without_command_reports_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as raised:
        main([])
    assert raised.value.code == 2
    assert "the following arguments are required: command" in (capsys.readouterr().err)


def test_cli_parser_registers_only_commands_dispatched_by_main() -> None:
    parser = cli_app.build_parser()
    subparsers = next(
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    assert sorted(subparsers.choices) == [
        "compare",
        "dataset",
        "gate",
        "init",
        "inspect",
        "run",
        "validate",
    ]


def test_cli_maps_builtin_exceptions_to_input_error(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*args: object, **kwargs: object) -> object:
        raise ValueError("boom")

    monkeypatch.setattr(cli_app, "compare_result_files", fail)

    assert main(["compare", "a.json", "b.json"]) == 2
    captured = capsys.readouterr()
    assert captured.err == "retrieval-lab: configuration or input error\n"
    assert "Traceback" not in captured.err


def test_inspect_text_output_lists_quality_gates(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    query = QueryEvaluation(
        query_id="q-1",
        retrieved_ids=("doc-1",),
        metrics_by_cutoff={1: {"recall": 1.0}},
    )
    result = EvaluationResult(
        run_id="run",
        metrics={"keyword": RetrieverMetrics({1: {"recall": 1.0}})},
        query_results={"keyword": (query,)},
        manifest={
            "dataset_hash": "d" * 64,
            "query_ids": ["q-1"],
            "relevance_level": "document",
            "metric_version": 1,
            "top_k": [1],
        },
    )
    report = evaluate_quality_gates(
        result,
        (QualityGateConfig(retriever="keyword", metric="recall@1", min_value=0.5),),
    )
    path = tmp_path / "result.json"
    result.with_quality_gates(report).save_json(path)

    assert main(["inspect", str(path)]) == 0
    text = capsys.readouterr().out
    assert "[0] keyword recall@1: PASS" in text


def test_inspect_text_output_handles_query_without_latency(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    query = QueryEvaluation(
        query_id="q-1",
        retrieved_ids=("doc-1",),
        metrics_by_cutoff={1: {"recall": 1.0}},
        search_latency_ms=None,
    )
    result = EvaluationResult(
        run_id="run",
        metrics={"keyword": RetrieverMetrics({1: {"recall": 1.0}})},
        query_results={"keyword": (query,)},
    )
    path = tmp_path / "result.json"
    result.save_json(path)

    assert main(["inspect", str(path), "--query-id", "q-1"]) == 0
    text = capsys.readouterr().out
    assert "query_evidence: q-1" in text
    assert "search_latency_ms" not in text


def test_compare_text_output_reports_diagnostics(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest: dict[str, object] = {
        "dataset_hash": "d" * 64,
        "query_ids": ["q-1"],
        "relevance_level": "document",
        "metric_version": 1,
        "top_k": [1],
    }

    def make_result(latency: dict[str, LatencyStats] | None) -> EvaluationResult:
        query = QueryEvaluation(
            query_id="q-1",
            retrieved_ids=("doc-1",),
            metrics_by_cutoff={1: {"recall": 0.5}},
            search_latency_ms=1.0 if latency else None,
        )
        return EvaluationResult(
            run_id="run",
            metrics={"keyword": RetrieverMetrics({1: {"recall": 0.5}})},
            query_results={"keyword": (query,)},
            latency=latency,
            manifest=manifest,
        )

    baseline = make_result(
        {
            "keyword": LatencyStats(
                mean_ms=1.0,
                p50_ms=1.0,
                p95_ms=1.0,
                max_ms=1.0,
                sample_count=1,
            )
        }
    )
    candidate = make_result(None)
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline.save_json(baseline_path)
    candidate.save_json(candidate_path)

    assert main(["compare", str(baseline_path), str(candidate_path)]) == 0
    text = capsys.readouterr().out
    assert "diagnostic: latency:" in text


def _write_beir_config(tmp_path: Path, *, split: str | None = None) -> Path:
    return _write_benchmark_config(
        tmp_path, dataset_format="beir", relative_path="beir-mini", split=split
    )


def _write_benchmark_config(
    tmp_path: Path,
    *,
    dataset_format: str,
    relative_path: str,
    split: str | None = None,
    extra_lines: tuple[str, ...] = (),
) -> Path:
    dataset_path = Path(__file__).parents[2] / "examples" / relative_path
    lines = [
        "schema_version: 1",
        *extra_lines,
        "dataset:",
        f"  path: {dataset_path}",
        f"  format: {dataset_format}",
    ]
    if split is not None:
        lines.append(f"  split: {split}")
    lines.extend(
        [
            "retrievers:",
            "  - name: keyword",
            "    type: keyword",
        ]
    )
    config = tmp_path / f"{dataset_format}.yaml"
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return config


def test_validate_and_run_beir_benchmark_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from retrieval_lab import load_beir_dataset

    config = _write_beir_config(tmp_path)
    benchmark = load_beir_dataset(Path(__file__).parents[2] / "examples" / "beir-mini")

    assert main(["validate", "--config", str(config), "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {
        "command": "validate",
        "document_count": len(benchmark.documents),
        "query_count": len(benchmark.dataset.queries),
        "retrievers": ["keyword"],
    }
    assert captured.err == ""

    output_dir = tmp_path / "artifacts"
    assert main(["run", "-c", str(config), "-o", str(output_dir), "-f", "json"]) == 0
    capsys.readouterr()
    result = load_result(output_dir / "result.json")
    assert result.manifest["excluded_query_ids"] == list(benchmark.excluded_query_ids)


def test_validate_benchmark_config_with_invalid_split_returns_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_beir_config(tmp_path, split="../escape")

    assert main(["validate", "--config", str(config)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "configuration or input error" in captured.err


def test_compare_reports_excluded_query_id_difference(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_beir_config(tmp_path)
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    assert main(["run", "-c", str(config), "-o", str(first_dir), "-f", "json"]) == 0
    capsys.readouterr()
    assert main(["run", "-c", str(config), "-o", str(second_dir), "-f", "json"]) == 0
    capsys.readouterr()

    candidate_path = second_dir / "result.json"
    payload = json.loads(candidate_path.read_text(encoding="utf-8"))
    payload["run"]["manifest"]["excluded_query_ids"] = []
    candidate_path.write_text(json.dumps(payload), encoding="utf-8")

    assert (
        main(
            [
                "compare",
                str(first_dir / "result.json"),
                str(candidate_path),
                "--json",
            ]
        )
        == 0
    )
    compare_payload = json.loads(capsys.readouterr().out)
    differences = compare_payload["variable_differences"]
    assert any(item["field"] == "excluded_query_ids" for item in differences)


def test_compare_benchmark_result_against_run_without_excluded_ids(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_beir_config(tmp_path)
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    assert main(["run", "-c", str(config), "-o", str(first_dir), "-f", "json"]) == 0
    capsys.readouterr()
    assert main(["run", "-c", str(config), "-o", str(second_dir), "-f", "json"]) == 0
    capsys.readouterr()

    candidate_path = second_dir / "result.json"
    payload = json.loads(candidate_path.read_text(encoding="utf-8"))
    del payload["run"]["manifest"]["excluded_query_ids"]
    candidate_path.write_text(json.dumps(payload), encoding="utf-8")

    assert (
        main(
            [
                "compare",
                str(first_dir / "result.json"),
                str(candidate_path),
                "--json",
            ]
        )
        == 0
    )
    compare_payload = json.loads(capsys.readouterr().out)
    differences = compare_payload["variable_differences"]
    assert any(item["field"] == "excluded_query_ids" for item in differences)


def test_validate_benchmark_config_with_missing_split_returns_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_beir_config(tmp_path, split="dev")

    assert main(["validate", "--config", str(config)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "configuration or input error" in captured.err


@pytest.mark.parametrize(
    ("dataset_format", "relative_path"),
    [
        ("beir", "beir-mini"),
        ("msmarco", "msmarco-mini"),
        ("natural_questions", "nq-mini.jsonl"),
    ],
)
def test_run_other_benchmark_config_formats(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    dataset_format: str,
    relative_path: str,
) -> None:
    from retrieval_lab import (
        load_beir_dataset,
        load_msmarco_dataset,
        load_natural_questions_dataset,
    )

    config = _write_benchmark_config(
        tmp_path, dataset_format=dataset_format, relative_path=relative_path
    )
    dataset_path = Path(__file__).parents[2] / "examples" / relative_path
    if dataset_format == "beir":
        benchmark = load_beir_dataset(dataset_path)
    elif dataset_format == "msmarco":
        benchmark = load_msmarco_dataset(dataset_path)
    else:
        benchmark = load_natural_questions_dataset(dataset_path)

    output_dir = tmp_path / f"artifacts-{dataset_format}"
    assert main(["run", "-c", str(config), "-o", str(output_dir), "-f", "json"]) == 0
    capsys.readouterr()
    result = load_result(output_dir / "result.json")
    assert result.manifest["excluded_query_ids"] == list(benchmark.excluded_query_ids)


@pytest.mark.parametrize(
    ("dataset_format", "relative_path"),
    [
        ("msmarco", "msmarco-mini"),
        ("natural_questions", "nq-mini.jsonl"),
    ],
)
def test_validate_other_benchmark_config_formats(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    dataset_format: str,
    relative_path: str,
) -> None:
    config = _write_benchmark_config(
        tmp_path, dataset_format=dataset_format, relative_path=relative_path
    )

    assert main(["validate", "--config", str(config), "--json"]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["command"] == "validate"
    assert payload["document_count"] > 0
    assert payload["query_count"] > 0
    assert payload["retrievers"] == ["keyword"]
    assert captured.err == ""


def test_validate_benchmark_config_with_unknown_format_returns_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_benchmark_config(
        tmp_path, dataset_format="csv", relative_path="beir-mini"
    )

    assert main(["validate", "--config", str(config)]) == 2
    assert capsys.readouterr().out == ""


def test_validate_benchmark_config_with_corpus_path_returns_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_benchmark_config(
        tmp_path,
        dataset_format="beir",
        relative_path="beir-mini",
        extra_lines=("corpus:", "  path: docs"),
    )

    assert main(["validate", "--config", str(config)]) == 2
    assert capsys.readouterr().out == ""
