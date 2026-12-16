from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

import retrieval_lab.application as application_module
from retrieval_lab.application import (
    ComparisonOutput,
    ComparisonRow,
    ExperimentOutput,
    GateOutput,
    InitializedProject,
    InspectionOutput,
    QueryEvidence,
    ValidationResult,
    compare_result_files,
    evaluate_configured_quality_gates,
    initialize_project,
    inspect_result,
    run_configured_experiment,
    validate_config_inputs,
)
from retrieval_lab.comparison import ComparabilityReport, MetricDelta, RunComparison
from retrieval_lab.domain.gates import QualityGateReport
from retrieval_lab.domain.results import (
    EvaluationResult,
    QueryEvaluation,
    RetrieverMetrics,
)
from retrieval_lab.evaluation.engine import content_hash
from retrieval_lab.exceptions import (
    ConfigurationError,
    DatasetValidationError,
    EvaluationError,
    IncomparableRunError,
)

_CONFIGURED_RUN_IDENTITY_FIELDS = {
    "chunk_hash",
    "dataset_hash",
    "index_hashes",
    "metric_version",
    "quality_gate_policy_hash",
    "relevance_level",
    "retrievers",
    "retriever_settings",
    "seed",
    "top_k",
}


def _recompute_configured_run_id(payload: dict[str, object]) -> None:
    run = payload["run"]
    assert isinstance(run, dict)
    manifest = run["manifest"]
    assert isinstance(manifest, dict)
    run["id"] = content_hash(
        {key: manifest[key] for key in sorted(_CONFIGURED_RUN_IDENTITY_FIELDS)}  # type: ignore[arg-type]
    )


def test_initialize_project_creates_a_runnable_unicode_template(
    tmp_path: Path,
) -> None:
    project = initialize_project(tmp_path / "実験")

    assert isinstance(project, InitializedProject)
    assert {path.relative_to(project.target).as_posix() for path in project.files} == {
        "retrieval-lab.yaml",
        "corpus/example.md",
        "evaluation.jsonl",
    }
    assert "schema_version: 1" in (project.target / "retrieval-lab.yaml").read_text(
        encoding="utf-8"
    )
    assert "サンプル" in (project.target / "corpus/example.md").read_text(
        encoding="utf-8"
    )
    assert (
        (project.target / "evaluation.jsonl").read_text(encoding="utf-8").endswith("\n")
    )


def test_initialized_project_serializes_deterministic_json(tmp_path: Path) -> None:
    project = initialize_project(tmp_path / "project")

    assert project.to_dict() == {
        "command": "init",
        "files": ["retrieval-lab.yaml", "corpus/example.md", "evaluation.jsonl"],
    }
    assert json.loads(project.to_json()) == project.to_dict()
    assert project.to_json() == (
        "{\n"
        '  "command": "init",\n'
        '  "files": [\n'
        '    "retrieval-lab.yaml",\n'
        '    "corpus/example.md",\n'
        '    "evaluation.jsonl"\n'
        "  ]\n"
        "}\n"
    )
    assert str(project.target) not in project.to_json()


def test_initialized_project_rejects_files_outside_the_target(
    tmp_path: Path,
) -> None:
    with pytest.raises(EvaluationError):
        InitializedProject(
            target=tmp_path / "project",
            files=(tmp_path / "elsewhere" / "file.md",),
        )


def test_initialize_preserves_existing_and_unrelated_files(tmp_path: Path) -> None:
    project = initialize_project(tmp_path / "project")
    unrelated = project.target / "keep.txt"
    unrelated.write_text("keep", encoding="utf-8")
    config = project.target / "retrieval-lab.yaml"
    config.write_text("custom", encoding="utf-8")

    with pytest.raises(ConfigurationError):
        initialize_project(project.target)
    initialize_project(project.target, force=True)

    assert unrelated.read_text(encoding="utf-8") == "keep"
    assert "schema_version: 1" in config.read_text(encoding="utf-8")


def test_initialize_rejects_file_target(tmp_path: Path) -> None:
    target = tmp_path / "file"
    target.write_text("not a project", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        initialize_project(target)


def test_initialize_rejects_symlinked_targets_and_template_parents(
    tmp_path: Path,
) -> None:
    real = tmp_path / "real"
    real.mkdir()
    linked_target = tmp_path / "linked-target"
    linked_target.symlink_to(real, target_is_directory=True)
    with pytest.raises(ConfigurationError):
        initialize_project(linked_target)

    project = tmp_path / "project"
    project.mkdir()
    linked_corpus = project / "corpus"
    linked_corpus.symlink_to(real, target_is_directory=True)
    with pytest.raises(ConfigurationError):
        initialize_project(project, force=True)


def test_initialize_allows_a_user_selected_symlinked_ancestor(tmp_path: Path) -> None:
    real_parent = tmp_path / "real-parent"
    real_parent.mkdir()
    linked_parent = tmp_path / "linked-parent"
    linked_parent.symlink_to(real_parent, target_is_directory=True)

    project = initialize_project(linked_parent / "project")

    assert (project.target / "retrieval-lab.yaml").is_file()


def test_run_rejects_file_or_symlink_output_directory(tmp_path: Path) -> None:
    project = initialize_project(tmp_path / "project")
    config = project.target / "retrieval-lab.yaml"
    output_file = project.target / "output-file"
    output_file.write_text("not a directory", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        run_configured_experiment(config, output_dir=output_file, formats=("json",))

    linked_output = project.target / "linked-output"
    linked_output.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ConfigurationError):
        run_configured_experiment(config, output_dir=linked_output, formats=("json",))


def test_validate_inputs_does_not_run_search(tmp_path: Path) -> None:
    project = initialize_project(tmp_path / "project")
    validated = validate_config_inputs(project.target / "retrieval-lab.yaml")

    assert validated.document_count == 1
    assert validated.query_count == 1
    assert validated.retriever_names == ("keyword", "bm25")
    assert validated.config.schema_version == 1


def test_validation_result_serializes_deterministic_json(tmp_path: Path) -> None:
    project = initialize_project(tmp_path / "project")
    validated = validate_config_inputs(project.target / "retrieval-lab.yaml")
    asymmetric = ValidationResult(
        config=validated.config,
        document_count=2,
        query_count=3,
        retriever_names=validated.retriever_names,
    )

    assert asymmetric.to_dict() == {
        "command": "validate",
        "document_count": 2,
        "query_count": 3,
        "retrievers": ["keyword", "bm25"],
    }
    assert json.loads(asymmetric.to_json()) == asymmetric.to_dict()
    assert asymmetric.to_json() == asymmetric.to_json()


def test_validate_inputs_checks_chunk_level_gold_ids(tmp_path: Path) -> None:
    project = initialize_project(tmp_path / "project")
    config_path = project.target / "retrieval-lab.yaml"
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            "relevance_level: document", "relevance_level: chunk"
        ),
        encoding="utf-8",
    )
    (project.target / "evaluation.jsonl").write_text(
        '{"query_id":"q","query":"検索","relevant":[{"id":"missing","relevance":1}]}\n',
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError):
        validate_config_inputs(config_path)


def test_run_configured_experiment_writes_selected_formats(tmp_path: Path) -> None:
    project = initialize_project(tmp_path / "project")
    output = run_configured_experiment(
        project.target / "retrieval-lab.yaml",
        output_dir=project.target / "out",
        formats=("html", "json", "json"),
    )

    assert isinstance(output, ExperimentOutput)
    assert output.formats == ("json", "html")
    assert [path.name for path in output.paths] == ["result.json", "report.html"]
    assert (project.target / "out/result.json").exists()
    assert (project.target / "out/report.html").exists()
    assert not (project.target / "out/summary.csv").exists()


def test_experiment_output_serializes_deterministic_json(tmp_path: Path) -> None:
    project = initialize_project(tmp_path / "project")
    output = run_configured_experiment(
        project.target / "retrieval-lab.yaml",
        output_dir=project.target / "out",
        formats=("csv", "json"),
    )

    assert output.to_dict() == {
        "command": "run",
        "files": ["result.json", "summary.csv", "per_query.csv"],
        "formats": ["json", "csv"],
        "run_id": output.result.run_id,
    }
    assert json.loads(output.to_json()) == output.to_dict()
    assert output.to_json() == (
        "{\n"
        '  "command": "run",\n'
        '  "files": [\n'
        '    "result.json",\n'
        '    "summary.csv",\n'
        '    "per_query.csv"\n'
        "  ],\n"
        '  "formats": [\n'
        '    "json",\n'
        '    "csv"\n'
        "  ],\n"
        f'  "run_id": "{output.result.run_id}"\n'
        "}\n"
    )
    assert str(project.target) not in output.to_json()


def test_run_uses_configured_formats_and_replaces_owned_outputs(tmp_path: Path) -> None:
    project = initialize_project(tmp_path / "project")
    config_path = project.target / "retrieval-lab.yaml"

    first = run_configured_experiment(config_path)
    (project.target / "reports/result.json").write_text("stale", encoding="utf-8")
    second = run_configured_experiment(config_path)

    assert first.formats == ("json", "csv", "html")
    assert [path.name for path in second.paths] == [
        "result.json",
        "summary.csv",
        "per_query.csv",
        "report.html",
    ]
    assert (
        (project.target / "reports/result.json")
        .read_text(encoding="utf-8")
        .startswith("{")
    )


def test_run_rejects_empty_or_unknown_format(tmp_path: Path) -> None:
    project = initialize_project(tmp_path / "project")
    config_path = project.target / "retrieval-lab.yaml"
    with pytest.raises(ConfigurationError):
        run_configured_experiment(config_path, formats=())
    with pytest.raises(ConfigurationError):
        run_configured_experiment(config_path, formats=("pdf",))


def test_application_rejects_invalid_boundary_inputs(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        initialize_project("")
    with pytest.raises(ConfigurationError):
        initialize_project(tmp_path / "bad-force", force=1)  # type: ignore[arg-type]

    project = initialize_project(tmp_path / "project")
    config_path = project.target / "retrieval-lab.yaml"
    with pytest.raises(ConfigurationError):
        run_configured_experiment(config_path, formats="json")  # type: ignore[arg-type]

    no_reports = config_path.read_text(encoding="utf-8").replace(
        "formats: [json, csv, html]", "formats: []"
    )
    config_path.write_text(no_reports, encoding="utf-8")
    with pytest.raises(ConfigurationError):
        run_configured_experiment(config_path)


def test_force_does_not_write_over_a_known_directory(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "retrieval-lab.yaml").mkdir()
    with pytest.raises(ConfigurationError):
        initialize_project(project, force=True)


def test_inspect_compare_and_gate_application_services(tmp_path: Path) -> None:
    project = initialize_project(tmp_path / "project")
    output = run_configured_experiment(project.target / "retrieval-lab.yaml")
    result_path = output.paths[0]

    inspection = inspect_result(result_path, query_id="q-example")
    assert inspection.result.run_id == output.result.run_id
    assert [row.retriever for row in inspection.evidence] == ["bm25", "keyword"]
    inspection_payload = json.loads(inspection.to_json())
    assert inspection_payload["query"]["query_id"] == "q-example"
    assert inspection_payload["query"]["evidence"][0]["retrieved_ids_by_cutoff"] == {
        "1": ["example.md"],
        "3": ["example.md"],
    }

    comparison = compare_result_files(result_path, result_path)
    assert comparison.comparison.baseline_run_id == output.result.run_id
    assert comparison.rows
    assert any(row.direction == "lower_is_better" for row in comparison.rows)
    assert json.loads(comparison.to_json())["common_retrievers"] == [
        "bm25",
        "keyword",
    ]

    passing = evaluate_configured_quality_gates(
        project.target / "retrieval-lab.yaml", result_path
    )
    assert passing.report.passed

    config_path = project.target / "retrieval-lab.yaml"
    failing_gate = (
        "quality_gates:\n  - retriever: bm25\n    metric: recall@1\n    min_value: 2.0"
    )
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            "quality_gates: []",
            failing_gate,
        ),
        encoding="utf-8",
    )
    failing = evaluate_configured_quality_gates(config_path, result_path)
    assert not failing.report.passed
    assert json.loads(failing.to_json())["passed"] is False


def test_gate_application_restores_embedded_candidate_gates(tmp_path: Path) -> None:
    project = initialize_project(tmp_path / "project")
    config_path = project.target / "retrieval-lab.yaml"
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            "quality_gates: []",
            "quality_gates:\n  - retriever: bm25\n    metric: recall@1\n"
            "    min_value: 0.0",
        ),
        encoding="utf-8",
    )
    output = run_configured_experiment(config_path)

    restored = evaluate_configured_quality_gates(output.paths[0])
    restored_by_keyword = evaluate_configured_quality_gates(
        candidate_path=output.paths[0]
    )

    assert restored.report.passed
    assert restored_by_keyword.report.passed
    payload = json.loads(output.paths[0].read_text(encoding="utf-8"))
    payload["run"]["manifest"]["config"]["quality_gates"] = []
    output.paths[0].write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="embedded quality gates"):
        evaluate_configured_quality_gates(output.paths[0])


def test_embedded_gate_rejects_invalid_manifest_and_policy_tampering(
    tmp_path: Path,
) -> None:
    project = initialize_project(tmp_path / "project")
    config_path = project.target / "retrieval-lab.yaml"
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            "quality_gates: []",
            "quality_gates:\n  - retriever: bm25\n    metric: recall@1\n"
            "    min_value: 0.0",
        ),
        encoding="utf-8",
    )
    output = run_configured_experiment(config_path)
    original = json.loads(output.paths[0].read_text(encoding="utf-8"))

    invalid_manifest = json.loads(json.dumps(original))
    invalid_manifest["run"]["manifest"]["top_k"] = []
    output.paths[0].write_text(json.dumps(invalid_manifest), encoding="utf-8")
    with pytest.raises(IncomparableRunError, match="producer manifest"):
        evaluate_configured_quality_gates(output.paths[0])

    changed_policy = json.loads(json.dumps(original))
    changed_policy["run"]["manifest"]["config"]["quality_gates"][0]["min_value"] = 1.0
    output.paths[0].write_text(json.dumps(changed_policy), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="policy"):
        evaluate_configured_quality_gates(output.paths[0])


def test_embedded_gate_policy_participates_in_configured_run_id(tmp_path: Path) -> None:
    project = initialize_project(tmp_path / "project")
    config_path = project.target / "retrieval-lab.yaml"
    base = config_path.read_text(encoding="utf-8")
    config_path.write_text(
        base.replace(
            "quality_gates: []",
            "quality_gates:\n  - retriever: bm25\n    metric: recall@1\n"
            "    min_value: 0.0",
        ),
        encoding="utf-8",
    )
    first = run_configured_experiment(config_path).result
    config_path.write_text(
        base.replace(
            "quality_gates: []",
            "quality_gates:\n  - retriever: bm25\n    metric: recall@1\n"
            "    min_value: 1.0",
        ),
        encoding="utf-8",
    )
    second = run_configured_experiment(config_path).result

    assert first.run_id != second.run_id
    assert (
        first.manifest["quality_gate_policy_hash"]
        != second.manifest["quality_gate_policy_hash"]
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("seed", -1),
        ("chunk_hash", 7),
        ("retrievers", []),
        ("retriever_settings", []),
        ("index_hashes", []),
    ],
)
def test_embedded_gate_rejects_forged_producer_identity_shapes(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    project = initialize_project(tmp_path / "project")
    config_path = project.target / "retrieval-lab.yaml"
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            "quality_gates: []",
            "quality_gates:\n  - retriever: bm25\n    metric: recall@1\n"
            "    min_value: 0.0",
        ),
        encoding="utf-8",
    )
    output = run_configured_experiment(config_path)
    payload = json.loads(output.paths[0].read_text(encoding="utf-8"))
    payload["run"]["manifest"][field] = value
    _recompute_configured_run_id(payload)
    output.paths[0].write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ConfigurationError, match="candidate result manifest"):
        evaluate_configured_quality_gates(output.paths[0])


def test_artifact_only_gate_uses_matching_baseline_policy_as_authority(
    tmp_path: Path,
) -> None:
    project = initialize_project(tmp_path / "project")
    config_path = project.target / "retrieval-lab.yaml"
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            "quality_gates: []",
            "quality_gates:\n  - retriever: bm25\n    metric: recall@1\n"
            "    min_value: 1.1",
        ),
        encoding="utf-8",
    )
    output = run_configured_experiment(config_path)
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(output.result.to_json(), encoding="utf-8")
    candidate_path = tmp_path / "candidate.json"
    payload = json.loads(output.result.to_json())
    gates = payload["run"]["manifest"]["config"]["quality_gates"]
    gates[0]["min_value"] = 0.0
    payload["run"]["manifest"]["quality_gate_policy_hash"] = content_hash(gates)
    _recompute_configured_run_id(payload)
    candidate_path.write_text(json.dumps(payload), encoding="utf-8")

    assert evaluate_configured_quality_gates(candidate_path).report.passed
    with pytest.raises(ConfigurationError, match="policies differ"):
        evaluate_configured_quality_gates(
            candidate_path,
            baseline_path=baseline_path,
        )


def test_compare_output_exposes_experimental_variable_differences(
    tmp_path: Path,
) -> None:
    first = initialize_project(tmp_path / "first")
    second = initialize_project(tmp_path / "second")
    first_output = run_configured_experiment(first.target / "retrieval-lab.yaml")
    second_output = run_configured_experiment(second.target / "retrieval-lab.yaml")

    comparison = compare_result_files(first_output.paths[0], second_output.paths[0])
    payload = comparison.to_dict()

    assert payload["variable_differences"]
    assert any(item["field"] == "runtime" for item in payload["variable_differences"])
    assert all(
        set(item) == {"field", "reason"} for item in payload["variable_differences"]
    )


def test_inspection_rejects_unknown_query_and_allows_symlinked_ancestor(
    tmp_path: Path,
) -> None:
    project = initialize_project(tmp_path / "project")
    output = run_configured_experiment(project.target / "retrieval-lab.yaml")
    result_path = output.paths[0]
    linked_parent = tmp_path / "linked-reports"
    linked_parent.symlink_to(result_path.parent, target_is_directory=True)

    inspected = inspect_result(linked_parent / result_path.name)
    assert inspected.result.run_id == output.result.run_id
    with pytest.raises(ConfigurationError):
        inspect_result(result_path, query_id="missing-query")


def _gated_output(tmp_path: Path) -> ExperimentOutput:
    project = initialize_project(tmp_path / "project")
    config_path = project.target / "retrieval-lab.yaml"
    template = config_path.read_text(encoding="utf-8")
    assert "quality_gates: []" in template
    config_path.write_text(
        template.replace(
            "quality_gates: []",
            "quality_gates:\n  - retriever: bm25\n    metric: recall@1\n"
            "    min_value: 0.0",
        ),
        encoding="utf-8",
    )
    return run_configured_experiment(config_path)


def _load_payload(output: ExperimentOutput) -> dict[str, object]:
    return json.loads(output.paths[0].read_text(encoding="utf-8"))


def _rewrite_result(output: ExperimentOutput, payload: dict[str, object]) -> Path:
    output.paths[0].write_text(json.dumps(payload), encoding="utf-8")
    return output.paths[0]


def _manifest(payload: dict[str, object]) -> dict[str, object]:
    run = payload["run"]
    assert isinstance(run, dict)
    manifest = run["manifest"]
    assert isinstance(manifest, dict)
    return manifest


def _first_gate(payload: dict[str, object]) -> dict[str, object]:
    config = _manifest(payload)["config"]
    assert isinstance(config, dict)
    gates = config["quality_gates"]
    assert isinstance(gates, list)
    gate = gates[0]
    assert isinstance(gate, dict)
    return gate


def test_initialize_rejects_missing_or_invalid_target_values() -> None:
    with pytest.raises(ConfigurationError, match="must be provided"):
        initialize_project(None)  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="must be a valid path"):
        initialize_project(123)  # type: ignore[arg-type]


def test_initialize_wraps_inaccessible_project_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_exists(self: Path) -> bool:
        raise OSError("denied")

    monkeypatch.setattr(Path, "exists", broken_exists)

    with pytest.raises(ConfigurationError, match="project target is not accessible"):
        initialize_project(tmp_path / "project")


def test_initialize_wraps_project_directory_creation_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_mkdir(
        self: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False
    ) -> None:
        raise OSError("denied")

    monkeypatch.setattr(Path, "mkdir", broken_mkdir)

    with pytest.raises(ConfigurationError, match="could not create project directory"):
        initialize_project(tmp_path / "project")


def test_initialize_wraps_inaccessible_template_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_exists = Path.exists

    def flaky_exists(self: Path) -> bool:
        if self.name == "evaluation.jsonl":
            raise OSError("denied")
        return original_exists(self)

    monkeypatch.setattr(Path, "exists", flaky_exists)

    with pytest.raises(ConfigurationError, match="template path is not accessible"):
        initialize_project(tmp_path / "project")


def test_initialize_wraps_template_write_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_write_text(
        self: Path,
        data: str,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> int:
        raise OSError("denied")

    monkeypatch.setattr(Path, "write_text", broken_write_text)

    with pytest.raises(ConfigurationError, match="could not write project template"):
        initialize_project(tmp_path / "project")


def test_path_checks_wrap_symlink_probe_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_is_symlink(self: Path) -> bool:
        raise OSError("denied")

    monkeypatch.setattr(Path, "is_symlink", broken_is_symlink)

    with pytest.raises(ConfigurationError, match=r"^path is not accessible$"):
        initialize_project(tmp_path / "project")


def test_run_requires_an_output_directory_for_selected_formats(
    tmp_path: Path,
) -> None:
    project = initialize_project(tmp_path / "project")
    config_path = project.target / "retrieval-lab.yaml"
    template = config_path.read_text(encoding="utf-8")
    assert "  output_dir: reports\n" in template
    config_path.write_text(
        template.replace("  output_dir: reports\n", ""),
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match="an output directory is required"):
        run_configured_experiment(config_path, formats=("json",))


def test_run_csv_only_skips_the_json_report(tmp_path: Path) -> None:
    project = initialize_project(tmp_path / "project")
    output_dir = project.target / "out"

    output = run_configured_experiment(
        project.target / "retrieval-lab.yaml",
        output_dir=output_dir,
        formats=("csv",),
    )

    assert [path.name for path in output.paths] == ["summary.csv", "per_query.csv"]
    assert not (output_dir / "result.json").exists()
    assert not (output_dir / "report.html").exists()


def test_run_wraps_report_save_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = initialize_project(tmp_path / "project")

    def broken_save_json(self: EvaluationResult, path: Path) -> Path:
        raise EvaluationError("disk full")

    monkeypatch.setattr(EvaluationResult, "save_json", broken_save_json)

    with pytest.raises(
        EvaluationError, match="could not save experiment reports"
    ) as exc_info:
        run_configured_experiment(
            project.target / "retrieval-lab.yaml",
            output_dir=project.target / "out",
            formats=("json",),
        )
    assert isinstance(exc_info.value.__cause__, EvaluationError)


def test_run_rejects_non_sequence_formats(tmp_path: Path) -> None:
    project = initialize_project(tmp_path / "project")

    with pytest.raises(ConfigurationError, match="formats must be a sequence"):
        run_configured_experiment(
            project.target / "retrieval-lab.yaml",
            formats=123,  # type: ignore[arg-type]
        )


def test_run_wraps_inaccessible_output_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = initialize_project(tmp_path / "project")
    original_exists = Path.exists

    def flaky_exists(self: Path) -> bool:
        if self.name == "out":
            raise OSError("denied")
        return original_exists(self)

    monkeypatch.setattr(Path, "exists", flaky_exists)

    with pytest.raises(ConfigurationError, match="output directory is not accessible"):
        run_configured_experiment(
            project.target / "retrieval-lab.yaml",
            output_dir=project.target / "out",
            formats=("json",),
        )


def test_inspect_rejects_blank_or_non_string_query_ids(tmp_path: Path) -> None:
    project = initialize_project(tmp_path / "project")
    output = run_configured_experiment(project.target / "retrieval-lab.yaml")

    with pytest.raises(ConfigurationError, match="query_id must be a non-empty string"):
        inspect_result(output.paths[0], query_id=" ")
    with pytest.raises(ConfigurationError, match="query_id must be a non-empty string"):
        inspect_result(output.paths[0], query_id=123)  # type: ignore[arg-type]


def test_inspect_wraps_inaccessible_result_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = initialize_project(tmp_path / "project")
    output = run_configured_experiment(project.target / "retrieval-lab.yaml")

    def broken_exists(self: Path) -> bool:
        raise OSError("denied")

    monkeypatch.setattr(Path, "exists", broken_exists)

    with pytest.raises(ConfigurationError, match="result path is not accessible"):
        inspect_result(output.paths[0])


def test_gate_evaluation_requires_a_candidate_path() -> None:
    with pytest.raises(
        ConfigurationError, match="candidate result path must be provided"
    ):
        evaluate_configured_quality_gates()


def test_embedded_gates_require_an_embedded_config(tmp_path: Path) -> None:
    output = _gated_output(tmp_path)
    payload = _load_payload(output)
    _manifest(payload).pop("config")

    with pytest.raises(ConfigurationError, match="does not contain embedded"):
        evaluate_configured_quality_gates(_rewrite_result(output, payload))


def test_embedded_gates_reject_malformed_entries(tmp_path: Path) -> None:
    output = _gated_output(tmp_path)
    payload = _load_payload(output)
    config = _manifest(payload)["config"]
    assert isinstance(config, dict)
    config["quality_gates"] = [{"retriever": "bm25"}]

    with pytest.raises(
        ConfigurationError, match=r"quality_gates\[0\] is invalid"
    ) as exc_info:
        evaluate_configured_quality_gates(_rewrite_result(output, payload))
    assert exc_info.value.__cause__ is None


def test_embedded_gates_reject_non_string_fields(tmp_path: Path) -> None:
    output = _gated_output(tmp_path)
    payload = _load_payload(output)
    _first_gate(payload)["retriever"] = 123

    with pytest.raises(
        ConfigurationError, match=r"quality_gates\[0\] is invalid"
    ) as exc_info:
        evaluate_configured_quality_gates(_rewrite_result(output, payload))
    assert "candidate embedded quality_gates[0].retriever must be a string" in str(
        exc_info.value.__cause__
    )


def test_embedded_gates_reject_non_numeric_thresholds(tmp_path: Path) -> None:
    output = _gated_output(tmp_path)
    payload = _load_payload(output)
    _first_gate(payload)["min_value"] = True

    with pytest.raises(
        ConfigurationError, match=r"quality_gates\[0\] is invalid"
    ) as exc_info:
        evaluate_configured_quality_gates(_rewrite_result(output, payload))
    assert "must be numeric" in str(exc_info.value.__cause__)


def test_embedded_gates_reject_thresholds_that_overflow_floats(
    tmp_path: Path,
) -> None:
    output = _gated_output(tmp_path)
    payload = _load_payload(output)
    _first_gate(payload)["min_value"] = 10**400

    with pytest.raises(
        ConfigurationError, match=r"quality_gates\[0\] is invalid"
    ) as exc_info:
        evaluate_configured_quality_gates(_rewrite_result(output, payload))
    assert "must be finite" in str(exc_info.value.__cause__)


def test_embedded_candidate_requires_all_identity_fields(tmp_path: Path) -> None:
    output = _gated_output(tmp_path)
    payload = _load_payload(output)
    _manifest(payload).pop("seed")

    with pytest.raises(ConfigurationError, match="missing configured run identity"):
        evaluate_configured_quality_gates(_rewrite_result(output, payload))


def test_embedded_candidate_rejects_a_non_hash_run_id(tmp_path: Path) -> None:
    output = _gated_output(tmp_path)
    payload = _load_payload(output)
    run = payload["run"]
    assert isinstance(run, dict)
    run["id"] = "not-a-hash"

    with pytest.raises(ConfigurationError, match="run ID must be a SHA-256 hash"):
        evaluate_configured_quality_gates(_rewrite_result(output, payload))


def test_embedded_candidate_rejects_a_mismatched_run_id(tmp_path: Path) -> None:
    output = _gated_output(tmp_path)
    payload = _load_payload(output)
    run = payload["run"]
    assert isinstance(run, dict)
    run["id"] = "e" * 64

    with pytest.raises(ConfigurationError, match="run identity does not match"):
        evaluate_configured_quality_gates(_rewrite_result(output, payload))


def test_query_evidence_omits_cutoffs_when_not_recorded() -> None:
    evidence = QueryEvidence(
        retriever="keyword",
        query_id="q",
        retrieved_ids=("doc",),
        metrics=(),
        search_latency_ms=None,
        warnings=(),
    )

    assert "retrieved_ids_by_cutoff" not in evidence.to_dict()


def test_inspection_output_omits_the_query_without_a_query_id(
    tmp_path: Path,
) -> None:
    project = initialize_project(tmp_path / "project")
    output = run_configured_experiment(project.target / "retrieval-lab.yaml")
    inspection = InspectionOutput(result=output.result, query_id=None, evidence=())

    assert "query" not in inspection.to_dict()


def test_inspection_output_rejects_non_finite_evidence_metrics() -> None:
    with pytest.raises(EvaluationError, match="must be finite"):
        QueryEvidence(
            retriever="bm25",
            query_id="q",
            retrieved_ids=(),
            metrics=(("recall@1", float("nan")),),
            search_latency_ms=None,
            warnings=(),
        )


def test_reject_symlink_components_stops_at_the_filesystem_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop path that is not an ancestor ends the walk at the root.

    Application callers always pass a stop equal to the path or one of its
    ancestors, so the non-ancestor case is exercised directly. Recording the
    visited paths proves the walk reaches the root exactly once instead of
    returning early or looping there.
    """
    path = tmp_path / "nested" / "leaf"
    visited: list[Path] = []

    def recording_is_symlink(self: Path) -> bool:
        assert self not in visited, "symlink walk revisited a path"
        visited.append(self)
        return False

    monkeypatch.setattr(Path, "is_symlink", recording_is_symlink)

    application_module._reject_symlink_components(path, stop=tmp_path / "unrelated")

    assert visited == [path, *path.parents]


def test_reject_symlink_components_rejects_a_symlink_above_the_stop(
    tmp_path: Path,
) -> None:
    """The walk keeps checking components above a non-ancestor stop.

    Application callers always pass a stop equal to the path or one of its
    ancestors, so the non-ancestor case is exercised directly.
    """
    real = tmp_path / "real"
    real.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)

    with pytest.raises(ConfigurationError, match="path symlinks are not allowed"):
        application_module._reject_symlink_components(
            linked / "leaf", stop=tmp_path / "unrelated"
        )


def _valid_query_evidence(**overrides: object) -> QueryEvidence:
    values: dict[str, object] = {
        "retriever": "keyword",
        "query_id": "q1",
        "retrieved_ids": ("doc-1", "doc-2"),
        "metrics": (("ndcg@3", 0.5), ("recall@3", 1.0)),
        "search_latency_ms": 12.5,
        "warnings": ("slow",),
        "retrieved_ids_by_cutoff": ((3, ("doc-1", "doc-2")),),
    }
    values.update(overrides)
    return QueryEvidence(**values)  # type: ignore[arg-type]


def test_query_evidence_direct_construction_round_trips() -> None:
    evidence = _valid_query_evidence()

    assert evidence.to_dict() == {
        "metrics": {"ndcg@3": 0.5, "recall@3": 1.0},
        "query_id": "q1",
        "retrieved_ids": ["doc-1", "doc-2"],
        "retriever": "keyword",
        "search_latency_ms": 12.5,
        "warnings": ["slow"],
        "retrieved_ids_by_cutoff": {"3": ["doc-1", "doc-2"]},
    }


def test_query_evidence_normalizes_sequence_inputs() -> None:
    evidence = _valid_query_evidence(
        retrieved_ids=["doc-1"],
        metrics=[["ndcg@3", 1]],
        warnings=["w"],
        retrieved_ids_by_cutoff=[[3, ["doc-1"]]],
    )

    assert evidence.retrieved_ids == ("doc-1",)
    assert evidence.metrics == (("ndcg@3", 1.0),)
    assert evidence.warnings == ("w",)
    assert evidence.retrieved_ids_by_cutoff == ((3, ("doc-1",)),)


@pytest.mark.parametrize(
    "overrides",
    [
        {"retriever": ""},
        {"retriever": "\ud800bad"},
        {"retriever": 3},
        {"query_id": ""},
        {"query_id": "\ud800"},
        {"retrieved_ids": "doc-1"},
        {"retrieved_ids": ("doc-1", "doc-1")},
        {"retrieved_ids": ("doc-1", "")},
        {"retrieved_ids": ("doc-1", 3)},
        {"retrieved_ids": 3},
        {"metrics": (("ndcg@3", float("nan")),)},
        {"metrics": (("ndcg@3", float("inf")),)},
        {"metrics": (("", 0.5),)},
        {"metrics": (("ndcg@3", 0.1), ("ndcg@3", 0.9))},
        {"metrics": (("ndcg@3", "high"),)},
        {"metrics": (("ndcg@3", True),)},
        {"metrics": ("ndcg@3",)},
        {"metrics": ((("ndcg@3", 0.5, 0.6)),)},
        {"metrics": "ndcg@3"},
        {"metrics": bytearray()},
        {"search_latency_ms": -5.0},
        {"search_latency_ms": float("nan")},
        {"search_latency_ms": False},
        {"search_latency_ms": "fast"},
        {"warnings": "slow"},
        {"warnings": ("",)},
        {"warnings": ("\ud800",)},
        {"retrieved_ids": bytearray()},
        {"retrieved_ids": b""},
        {"retrieved_ids": memoryview(b"")},
        {"metrics": memoryview(b"")},
        {"warnings": bytearray()},
        {"warnings": b""},
        {"retrieved_ids_by_cutoff": bytearray()},
        {"retrieved_ids_by_cutoff": b""},
        {"retrieved_ids_by_cutoff": ((1, memoryview(b"")),)},
        {"retrieved_ids_by_cutoff": ((-1, ("doc-1",)),)},
        {"retrieved_ids_by_cutoff": ((0, ("doc-1",)),)},
        {"metrics": {}},
        {"metrics": ({"ndcg@3": 0.5},)},
        {"retrieved_ids_by_cutoff": ((1.0, ("doc-1",)),)},
        {"retrieved_ids_by_cutoff": ((True, ("doc-1",)),)},
        {"retrieved_ids_by_cutoff": ((3, ("doc-1", "doc-1")),)},
        {"retrieved_ids_by_cutoff": ((3, ("doc-1",)), (3, ("doc-1",)))},
        {"retrieved_ids_by_cutoff": ((3, "doc-1"),)},
    ],
)
def test_query_evidence_rejects_invalid_direct_construction(
    overrides: dict[str, object],
) -> None:
    with pytest.raises(EvaluationError):
        _valid_query_evidence(**overrides)


class _ExplodingSequence(list):  # type: ignore[type-arg]
    def __iter__(self):  # type: ignore[no-untyped-def]
        raise RuntimeError("iteration failed")


def test_query_evidence_rejects_containers_that_fail_to_iterate() -> None:
    with pytest.raises(EvaluationError):
        _valid_query_evidence(retrieved_ids=_ExplodingSequence(["doc-1"]))
    with pytest.raises(EvaluationError):
        _valid_query_evidence(metrics=_ExplodingSequence([("ndcg@3", 0.5)]))
    with pytest.raises(EvaluationError):
        _valid_query_evidence(search_latency_ms=10**400)


def test_inspection_output_serialization_still_rejects_tampered_evidence(
    tmp_path: Path,
) -> None:
    project = initialize_project(tmp_path / "project")
    output = run_configured_experiment(project.target / "retrieval-lab.yaml")
    evidence = _valid_query_evidence()
    object.__setattr__(evidence, "metrics", (("recall@1", float("nan")),))
    inspection = InspectionOutput(
        result=output.result,
        query_id="q1",
        evidence=(evidence,),
    )

    with pytest.raises(EvaluationError, match="could not be serialized"):
        inspection.to_json()


class _MutatingCutoffs(list):  # type: ignore[type-arg]
    def __iter__(self):  # type: ignore[no-untyped-def]
        ids = ["doc-1", "doc-1"]
        yield (2, ids)
        ids[:] = ["doc-2"]
        yield (3, ids)


def test_query_evidence_validates_pairs_before_advancing_the_container() -> None:
    with pytest.raises(EvaluationError):
        _valid_query_evidence(retrieved_ids_by_cutoff=_MutatingCutoffs())


class _MutatingPair(list):  # type: ignore[type-arg]
    def __iter__(self):  # type: ignore[no-untyped-def]
        ids = ["doc-1", "doc-1"]
        yield 2
        yield ids
        ids[:] = ["doc-2"]


def test_query_evidence_validates_a_pair_before_consuming_past_it() -> None:
    with pytest.raises(EvaluationError):
        _valid_query_evidence(retrieved_ids_by_cutoff=(_MutatingPair(),))


def test_query_evidence_rejects_short_pairs() -> None:
    with pytest.raises(EvaluationError):
        _valid_query_evidence(metrics=((("ndcg@3",),)))
    with pytest.raises(EvaluationError):
        _valid_query_evidence(retrieved_ids_by_cutoff=(((),)))


def test_query_evidence_rejects_a_cutoff_beyond_the_int_str_digit_limit() -> None:
    limit = sys.get_int_max_str_digits()
    if limit == 0:
        pytest.skip("interpreter int-to-string digit limit is disabled")

    with pytest.raises(EvaluationError):
        _valid_query_evidence(
            retrieved_ids_by_cutoff=((10 ** (limit + 10), ("doc-1",)),)
        )


def test_query_evidence_normalizes_int_numbers_like_query_evaluation() -> None:
    evidence = _valid_query_evidence(
        metrics=(("count", 2**53 + 1),),
        search_latency_ms=2**53 + 1,
    )

    # QueryEvaluation normalizes through the shared finite/ranged float
    # helpers, so integer inputs become floats with the same rounding.
    assert evidence.metrics == (("count", float(2**53 + 1)),)
    assert evidence.search_latency_ms == float(2**53 + 1)


def test_query_evidence_accepts_boundary_values() -> None:
    evidence = _valid_query_evidence(
        metrics=(("score", -0.5),),
        search_latency_ms=0.0,
    )
    assert evidence.metrics == (("score", -0.5),)
    assert evidence.search_latency_ms == 0.0

    without_latency = _valid_query_evidence(search_latency_ms=None)
    assert without_latency.search_latency_ms is None
    assert without_latency.to_dict()["search_latency_ms"] is None


def _valid_comparison_row(**overrides: object) -> ComparisonRow:
    values: dict[str, object] = {
        "retriever": "keyword",
        "metric": "ndcg",
        "cutoff": 3,
        "baseline": 0.4,
        "candidate": 0.6,
        "absolute_delta": 0.2,
        "relative_delta": 0.5,
        "relative_status": "defined",
        "direction": "higher_is_better",
        "classification": "improved",
    }
    values.update(overrides)
    return ComparisonRow(**values)  # type: ignore[arg-type]


def test_comparison_row_direct_construction_round_trips() -> None:
    row = _valid_comparison_row()

    assert row.to_dict() == {
        "absolute_delta": 0.2,
        "baseline": 0.4,
        "candidate": 0.6,
        "classification": "improved",
        "cutoff": 3,
        "direction": "higher_is_better",
        "metric": "ndcg",
        "relative_delta": 0.5,
        "relative_status": "defined",
        "retriever": "keyword",
    }


def test_comparison_row_accepts_none_cutoff_and_relative_delta() -> None:
    row = _valid_comparison_row(
        cutoff=None,
        relative_delta=None,
        relative_status="baseline_zero_both_zero",
        classification="unchanged",
        direction="lower_is_better",
    )

    assert row.cutoff is None
    assert row.relative_delta is None
    assert row.to_dict()["relative_status"] == "baseline_zero_both_zero"


def test_comparison_row_from_delta_still_round_trips() -> None:
    delta = MetricDelta(
        retriever="keyword",
        metric="ndcg",
        cutoff=3,
        baseline=0.4,
        candidate=0.6,
        absolute_delta=0.2,
        relative_delta=0.5,
        relative_status="defined",
        classification="improved",
        direction="higher_is_better",
    )

    row = ComparisonRow.from_delta(delta)

    assert row.to_dict() == _valid_comparison_row().to_dict()


@pytest.mark.parametrize(
    "overrides",
    [
        {"retriever": ""},
        {"retriever": "\ud800bad"},
        {"retriever": 3},
        {"metric": ""},
        {"metric": "\ud800"},
        {"cutoff": -3},
        {"cutoff": 0},
        {"cutoff": True},
        {"cutoff": 1.5},
        {"cutoff": "3"},
        {"baseline": float("nan")},
        {"baseline": float("inf")},
        {"baseline": "high"},
        {"baseline": True},
        {"candidate": float("nan")},
        {"candidate": float("-inf")},
        {"absolute_delta": float("nan")},
        {"absolute_delta": 10**400},
        {"relative_delta": float("nan")},
        {"relative_delta": float("inf")},
        {"relative_status": "bogus"},
        {"relative_status": ""},
        {"relative_status": None},
        {"direction": "bogus"},
        {"direction": "higher-is-better"},
        {"classification": "bogus"},
        {"classification": "improved "},
    ],
)
def test_comparison_row_rejects_invalid_direct_construction(
    overrides: dict[str, object],
) -> None:
    with pytest.raises(EvaluationError):
        _valid_comparison_row(**overrides)


def test_comparison_row_accepts_baseline_zero_and_regressed() -> None:
    row = _valid_comparison_row(
        baseline=0.0,
        candidate=0.6,
        absolute_delta=0.6,
        relative_delta=None,
        relative_status="baseline_zero",
        direction="lower_is_better",
        classification="regressed",
    )

    assert row.relative_status == "baseline_zero"
    assert row.classification == "regressed"


def test_comparison_row_rejects_an_oversized_cutoff() -> None:
    limit = sys.get_int_max_str_digits()
    if limit == 0:
        pytest.skip("interpreter int-to-string digit limit is disabled")

    with pytest.raises(EvaluationError):
        _valid_comparison_row(cutoff=10 ** (limit + 10))


class _AlwaysEqual(str):
    def __eq__(self, other: object) -> bool:
        return True

    __hash__ = str.__hash__


def test_comparison_row_normalizes_choice_values_before_matching() -> None:
    with pytest.raises(EvaluationError):
        _valid_comparison_row(classification=_AlwaysEqual("bogus"))
    with pytest.raises(EvaluationError):
        _valid_comparison_row(relative_status=_AlwaysEqual("bogus"))


def test_comparison_row_stores_choice_values_as_plain_strings() -> None:
    row = _valid_comparison_row(classification=_AlwaysEqual("improved"))

    assert type(row.classification) is str
    assert row.classification == "improved"
    assert row.classification != "regressed"


def _valid_validation_result(tmp_path: Path, **overrides: object) -> ValidationResult:
    project = initialize_project(tmp_path / "project")
    validated = validate_config_inputs(project.target / "retrieval-lab.yaml")
    values: dict[str, object] = {
        "config": validated.config,
        "document_count": 2,
        "query_count": 3,
        "retriever_names": ("keyword", "bm25"),
    }
    values.update(overrides)
    return ValidationResult(**values)  # type: ignore[arg-type]


def test_validation_result_direct_construction_round_trips(
    tmp_path: Path,
) -> None:
    result = _valid_validation_result(tmp_path, retriever_names=["keyword", "bm25"])

    assert result.retriever_names == ("keyword", "bm25")
    assert result.to_dict() == {
        "command": "validate",
        "document_count": 2,
        "query_count": 3,
        "retrievers": ["keyword", "bm25"],
    }
    assert json.loads(result.to_json()) == result.to_dict()


@pytest.mark.parametrize(
    "overrides",
    [
        {"config": object()},
        {"config": None},
        {"config": "config"},
        {"document_count": -1},
        {"document_count": True},
        {"document_count": 1.5},
        {"document_count": "2"},
        {"query_count": -2},
        {"query_count": False},
        {"retriever_names": ["keyword", "keyword"]},
        {"retriever_names": ["keyword", ""]},
        {"retriever_names": ["keyword", "\ud800"]},
        {"retriever_names": ["keyword", 3]},
        {"retriever_names": "keyword"},
        {"retriever_names": bytearray()},
        {"retriever_names": None},
    ],
)
def test_validation_result_rejects_invalid_direct_construction(
    tmp_path: Path, overrides: dict[str, object]
) -> None:
    with pytest.raises(EvaluationError):
        _valid_validation_result(tmp_path, **overrides)


def test_validation_result_rejects_counts_beyond_the_int_str_digit_limit(
    tmp_path: Path,
) -> None:
    limit = sys.get_int_max_str_digits()
    if limit == 0:
        pytest.skip("interpreter int-to-string digit limit is disabled")

    with pytest.raises(EvaluationError):
        _valid_validation_result(tmp_path, document_count=10 ** (limit + 10))


def test_validation_result_accepts_zero_counts(tmp_path: Path) -> None:
    result = _valid_validation_result(
        tmp_path, document_count=0, query_count=0, retriever_names=()
    )

    assert result.document_count == 0
    assert result.query_count == 0
    assert result.to_dict()["retrievers"] == []


class _Count(int):
    pass


def test_validation_result_normalizes_int_subclass_counts(
    tmp_path: Path,
) -> None:
    result = _valid_validation_result(
        tmp_path, document_count=_Count(2), query_count=_Count(3)
    )

    assert type(result.document_count) is int
    assert type(result.query_count) is int
    assert (result.document_count, result.query_count) == (2, 3)


class _PathLike(os.PathLike):  # type: ignore[type-arg]
    def __init__(self, raw: str) -> None:
        self._raw = raw

    def __fspath__(self) -> str:
        return self._raw


def test_initialized_project_direct_construction_round_trips(
    tmp_path: Path,
) -> None:
    target = tmp_path / "project"
    project = InitializedProject(
        target=_PathLike(str(target)),
        files=[_PathLike(str(target / "a.md")), target / "b.md"],
    )

    assert type(project.target) is type(target)
    assert project.target == target
    assert project.files == (target / "a.md", target / "b.md")
    assert project.to_dict() == {"command": "init", "files": ["a.md", "b.md"]}


@pytest.mark.parametrize(
    "overrides",
    [
        {"target": "notapath"},
        {"target": 3},
        {"target": None},
        {"files": "notatuple"},
        {"files": bytearray()},
        {"files": b""},
        {"files": memoryview(b"")},
        {"files": None},
        {"files": ("a.md",)},
        {"files": (3,)},
        {"files": (Path("/etc/passwd"),)},
    ],
)
def test_initialized_project_rejects_invalid_direct_construction(
    tmp_path: Path, overrides: dict[str, object]
) -> None:
    values: dict[str, object] = {
        "target": tmp_path / "project",
        "files": (tmp_path / "project" / "a.md",),
    }
    values.update(overrides)

    with pytest.raises(EvaluationError):
        InitializedProject(**values)  # type: ignore[arg-type]


def test_initialized_project_rejects_relative_files_for_an_absolute_target(
    tmp_path: Path,
) -> None:
    with pytest.raises(EvaluationError):
        InitializedProject(
            target=tmp_path / "project",
            files=(Path("relative.md"),),
        )


class _BrokenPathLike(os.PathLike):  # type: ignore[type-arg]
    def __fspath__(self) -> str:
        raise RuntimeError("no path available")


def test_initialized_project_rejects_a_path_like_that_cannot_be_read(
    tmp_path: Path,
) -> None:
    with pytest.raises(EvaluationError):
        InitializedProject(target=_BrokenPathLike(), files=())
    with pytest.raises(EvaluationError):
        InitializedProject(
            target=tmp_path / "project",
            files=(_BrokenPathLike(),),
        )
    with pytest.raises(EvaluationError):
        InitializedProject(
            target=tmp_path / "project",
            files=_ExplodingSequence([tmp_path / "project" / "a.md"]),
        )


def test_initialized_project_serialization_still_rejects_tampered_files(
    tmp_path: Path,
) -> None:
    project = InitializedProject(
        target=tmp_path / "project",
        files=(tmp_path / "project" / "a.md",),
    )
    object.__setattr__(project, "files", (tmp_path / "elsewhere" / "file.md",))

    with pytest.raises(EvaluationError):
        project.to_dict()
    with pytest.raises(EvaluationError):
        project.to_json()


def test_initialized_project_rejects_parent_directory_traversal(
    tmp_path: Path,
) -> None:
    target = tmp_path / "project"
    with pytest.raises(EvaluationError):
        InitializedProject(
            target=target,
            files=(target / ".." / "outside.md",),
        )
    with pytest.raises(EvaluationError):
        InitializedProject(
            target=tmp_path / ".." / "project",
            files=(),
        )
    with pytest.raises(EvaluationError):
        InitializedProject(target=target, files=(target,))


class _UnhashableMeta(type):
    __hash__ = None  # type: ignore[assignment]


class _InvalidTarget(metaclass=_UnhashableMeta):
    pass


def test_initialized_project_rejects_an_unhashable_metaclass_target(
    tmp_path: Path,
) -> None:
    with pytest.raises(EvaluationError):
        InitializedProject(target=_InvalidTarget(), files=())
    with pytest.raises(EvaluationError):
        InitializedProject(
            target=tmp_path / "project",
            files=(_InvalidTarget(),),
        )


class _SneakyStr(str):
    def split(self, *args: object) -> list[str]:
        return ["p", "../outside"]


class _SneakyPath:
    def __fspath__(self) -> str:
        return _SneakyStr("p/../outside")


class _ExplodingStr(str):
    def __bool__(self) -> bool:
        raise RuntimeError("broken path")


class _ExplodingPath:
    def __fspath__(self) -> str:
        return _ExplodingStr("p")


def test_initialized_project_normalizes_path_like_strings_before_parsing(
    tmp_path: Path,
) -> None:
    with pytest.raises(EvaluationError):
        InitializedProject(target=Path("p"), files=(_SneakyPath(),))

    # Normalizing through the plain string value defuses the exploding
    # subclass: the stored target is the plain path it names.
    exploded = InitializedProject(target=_ExplodingPath(), files=())
    assert exploded.target == Path("p")
    assert type(exploded.target) is type(Path("p"))

    with pytest.raises(EvaluationError):
        InitializedProject(
            target=tmp_path / "project",
            files=(_ExplodingPath(),),
        )


class _BytesPath:
    def __fspath__(self) -> bytes:
        return b"project"


def test_initialized_project_rejects_a_bytes_returning_path_like(
    tmp_path: Path,
) -> None:
    with pytest.raises(EvaluationError):
        InitializedProject(target=_BytesPath(), files=())
    with pytest.raises(EvaluationError):
        InitializedProject(
            target=tmp_path / "project",
            files=(_BytesPath(),),
        )


class _DisguisedPath(str):
    def __fspath__(self) -> str:
        return "/outside/file.md"


def test_initialized_project_rejects_strings_disguised_as_paths(
    tmp_path: Path,
) -> None:
    with pytest.raises(EvaluationError):
        InitializedProject(
            target=tmp_path / "project",
            files=(_DisguisedPath(str(tmp_path / "project" / "file.md")),),
        )
    with pytest.raises(EvaluationError):
        InitializedProject(target=_DisguisedPath("project"), files=())


def test_initialized_project_rejects_string_files_inside_the_target() -> None:
    with pytest.raises(EvaluationError):
        InitializedProject(
            target=Path("project"),
            files=("project/a.md",),
        )


def test_initialized_project_rejects_bytes_paths_inside_the_target(
    tmp_path: Path,
) -> None:
    inside = os.fsencode(tmp_path / "project" / "a.md")

    class _InsideBytesPath:
        def __fspath__(self) -> bytes:
            return inside

    with pytest.raises(EvaluationError):
        InitializedProject(
            target=tmp_path / "project",
            files=(_InsideBytesPath(),),
        )


def test_initialized_project_rejects_a_windows_drive_in_the_relative_name() -> None:
    with pytest.raises(EvaluationError):
        InitializedProject(
            target=Path("project"),
            files=(Path("project/C:/outside.md"),),
        )


def test_initialized_project_rejects_an_unordered_files_container(
    tmp_path: Path,
) -> None:
    with pytest.raises(EvaluationError):
        InitializedProject(
            target=tmp_path / "project",
            files={tmp_path / "project" / "a.md"},
        )


def test_initialized_project_rejects_backslash_path_forms() -> None:
    with pytest.raises(EvaluationError):
        InitializedProject(
            target=Path("project"),
            files=(Path(r"project/..\outside.md"),),
        )


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX path semantics")
def test_initialized_project_rejects_a_leading_backslash_name() -> None:
    with pytest.raises(EvaluationError):
        InitializedProject(
            target=Path("project"),
            files=(Path(r"project/\outside.md"),),
        )


def test_initialized_project_rejects_embedded_nul_characters() -> None:
    with pytest.raises(EvaluationError):
        InitializedProject(target=Path("pro\x00ject"), files=())
    with pytest.raises(EvaluationError):
        InitializedProject(
            target=Path("project"),
            files=(Path("project/a\x00.md"),),
        )


@pytest.mark.skipif(sys.platform != "win32", reason="Windows path semantics")
def test_initialized_project_rejects_a_rooted_windows_relative_name() -> None:
    with pytest.raises(EvaluationError):
        InitializedProject(target=Path("C:"), files=(Path("C:/outside.md"),))


def _valid_evaluation_result() -> EvaluationResult:
    return EvaluationResult(
        run_id="run-1",
        metrics={"keyword": RetrieverMetrics({1: {"recall": 1.0}})},
        query_results={
            "keyword": (
                QueryEvaluation(
                    query_id="q1",
                    retrieved_ids=("doc-1",),
                    metrics_by_cutoff={1: {"recall": 1.0}},
                ),
            )
        },
        manifest={},
    )


def _valid_experiment_output(**overrides: object) -> ExperimentOutput:
    values: dict[str, object] = {
        "result": _valid_evaluation_result(),
        "formats": ("json", "csv"),
        "paths": (Path("reports/result.json"), Path("reports/summary.csv")),
    }
    values.update(overrides)
    return ExperimentOutput(**values)  # type: ignore[arg-type]


def test_experiment_output_direct_construction_round_trips() -> None:
    output = _valid_experiment_output(
        formats=["json", "html"],
        paths=[_PathLike("reports/result.json"), Path("reports/report.html")],
    )

    assert output.formats == ("json", "html")
    assert output.paths == (Path("reports/result.json"), Path("reports/report.html"))
    assert all(type(path) is type(Path("reports")) for path in output.paths)
    assert output.to_dict() == {
        "command": "run",
        "files": ["result.json", "report.html"],
        "formats": ["json", "html"],
        "run_id": "run-1",
    }
    assert json.loads(output.to_json()) == output.to_dict()


@pytest.mark.parametrize(
    "overrides",
    [
        {"result": object()},
        {"result": None},
        {"result": "result"},
        {"formats": ("bogus",)},
        {"formats": ("json", 3)},
        {"formats": ("json", "")},
        {"formats": ("json", "\ud800")},
        {"formats": "json"},
        {"formats": None},
        {"paths": ("reports/result.json",)},
        {"paths": (3,)},
        {"paths": (None,)},
        {"paths": "reports/result.json"},
        {"paths": None},
    ],
)
def test_experiment_output_rejects_invalid_direct_construction(
    overrides: dict[str, object],
) -> None:
    with pytest.raises(EvaluationError):
        _valid_experiment_output(**overrides)


class _BytesPathLike(os.PathLike):  # type: ignore[type-arg]
    def __fspath__(self) -> bytes:
        return b"reports/result.json"


class _ExplodingPathLike(os.PathLike):  # type: ignore[type-arg]
    def __fspath__(self) -> str:
        raise RuntimeError("broken path")


class _ExplodingFormats(list):  # type: ignore[type-arg]
    def __iter__(self):  # type: ignore[no-untyped-def]
        raise RuntimeError("broken formats")


def test_experiment_output_rejects_broken_path_values() -> None:
    with pytest.raises(EvaluationError):
        _valid_experiment_output(paths=(_BytesPathLike(),))
    with pytest.raises(EvaluationError):
        _valid_experiment_output(paths=(_ExplodingPathLike(),))


def test_experiment_output_rejects_a_broken_formats_container() -> None:
    with pytest.raises(EvaluationError):
        _valid_experiment_output(formats=_ExplodingFormats(["json"]))


def test_experiment_output_preserves_paths_with_parent_components() -> None:
    output = _valid_experiment_output(paths=(Path("out/../reports/result.json"),))

    assert output.paths == (Path("out/../reports/result.json"),)
    assert output.to_dict()["files"] == ["result.json"]


def _valid_inspection_output(**overrides: object) -> InspectionOutput:
    values: dict[str, object] = {
        "result": _valid_evaluation_result(),
        "query_id": "q1",
        "evidence": (_valid_query_evidence(),),
    }
    values.update(overrides)
    return InspectionOutput(**values)  # type: ignore[arg-type]


def test_inspection_output_direct_construction_round_trips() -> None:
    output = _valid_inspection_output(evidence=[_valid_query_evidence()])

    assert isinstance(output.evidence, tuple)
    payload = output.to_dict()
    assert payload["run_id"] == "run-1"
    query = payload["query"]
    assert isinstance(query, dict)
    assert query["query_id"] == "q1"
    assert query["evidence"] == [_valid_query_evidence().to_dict()]
    assert json.loads(output.to_json()) == payload


def test_inspection_output_accepts_a_missing_query_id() -> None:
    output = _valid_inspection_output(query_id=None, evidence=())

    assert output.query_id is None
    assert "query" not in output.to_dict()


@pytest.mark.parametrize(
    "overrides",
    [
        {"result": object()},
        {"result": None},
        {"query_id": ""},
        {"query_id": "  "},
        {"query_id": "\ud800"},
        {"query_id": 3},
        {"query_id": b"q1"},
        {"evidence": ("x",)},
        {"evidence": (object(),)},
        {"evidence": (_valid_query_evidence(), "x")},
        {"evidence": "x"},
        {"evidence": None},
    ],
)
def test_inspection_output_rejects_invalid_direct_construction(
    overrides: dict[str, object],
) -> None:
    with pytest.raises(EvaluationError):
        _valid_inspection_output(**overrides)


class _ExplodingEvidence(list):  # type: ignore[type-arg]
    def __iter__(self):  # type: ignore[no-untyped-def]
        raise RuntimeError("broken evidence")


def test_inspection_output_rejects_a_broken_evidence_container() -> None:
    with pytest.raises(EvaluationError):
        _valid_inspection_output(evidence=_ExplodingEvidence([_valid_query_evidence()]))


def test_inspection_output_rejects_empty_string_and_generator_evidence() -> None:
    with pytest.raises(EvaluationError):
        _valid_inspection_output(evidence="")
    with pytest.raises(EvaluationError):
        _valid_inspection_output(evidence=(item for item in [_valid_query_evidence()]))


class _QueryId(str):
    pass


def test_inspection_output_normalizes_the_query_id_to_a_plain_string() -> None:
    output = _valid_inspection_output(query_id=_QueryId("q1"))

    assert type(output.query_id) is str
    assert output.query_id == "q1"


def _valid_run_comparison() -> RunComparison:
    return RunComparison("baseline", "candidate", ComparabilityReport(), {})


def _valid_comparison_output(**overrides: object) -> ComparisonOutput:
    values: dict[str, object] = {
        "comparison": _valid_run_comparison(),
        "rows": (_valid_comparison_row(),),
    }
    values.update(overrides)
    return ComparisonOutput(**values)  # type: ignore[arg-type]


def test_comparison_output_direct_construction_round_trips() -> None:
    output = _valid_comparison_output(rows=[_valid_comparison_row()])

    assert isinstance(output.rows, tuple)
    payload = output.to_dict()
    assert payload["baseline_run_id"] == "baseline"
    assert payload["candidate_run_id"] == "candidate"
    assert payload["metrics"] == [_valid_comparison_row().to_dict()]
    assert json.loads(output.to_json()) == payload


@pytest.mark.parametrize(
    "overrides",
    [
        {"comparison": object()},
        {"comparison": None},
        {"comparison": "comparison"},
        {"rows": ("x",)},
        {"rows": (object(),)},
        {"rows": (_valid_comparison_row(), "x")},
        {"rows": "x"},
        {"rows": ""},
        {"rows": None},
    ],
)
def test_comparison_output_rejects_invalid_direct_construction(
    overrides: dict[str, object],
) -> None:
    with pytest.raises(EvaluationError):
        _valid_comparison_output(**overrides)


def test_comparison_output_rejects_a_broken_rows_container() -> None:
    with pytest.raises(EvaluationError):
        _valid_comparison_output(rows=_ExplodingEvidence([_valid_comparison_row()]))
    with pytest.raises(EvaluationError):
        _valid_comparison_output(rows=(row for row in [_valid_comparison_row()]))


def _valid_gate_output(**overrides: object) -> GateOutput:
    values: dict[str, object] = {
        "report": QualityGateReport("run-1", None, ()),
    }
    values.update(overrides)
    return GateOutput(**values)  # type: ignore[arg-type]


def test_gate_output_direct_construction_round_trips() -> None:
    output = _valid_gate_output()

    assert output.to_dict() == {
        "command": "gate",
        "baseline_run_id": None,
        "candidate_run_id": "run-1",
        "passed": True,
        "quality_gates": [],
    }
    assert json.loads(output.to_json()) == output.to_dict()


@pytest.mark.parametrize(
    "report",
    [object(), None, "report", 3, ()],
)
def test_gate_output_rejects_a_non_report_value(report: object) -> None:
    with pytest.raises(EvaluationError):
        _valid_gate_output(report=report)
