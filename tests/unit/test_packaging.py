"""Release-candidate metadata, documentation, and artifact contracts."""

from __future__ import annotations

import contextlib
import email
import io
import json
import os
import re
import subprocess
import sys
import sysconfig
import tarfile
import tomllib
import zipfile
from pathlib import Path, PurePosixPath

import pytest
import yaml

from retrieval_lab import Document, EvaluationQuery, EvaluationRunner

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_URLS = {
    "Homepage": "https://github.com/M4kuq/retrieval-lab",
    "Documentation": "https://m4kuq.github.io/retrieval-lab/",
    "Repository": "https://github.com/M4kuq/retrieval-lab",
    "Issues": "https://github.com/M4kuq/retrieval-lab/issues",
    "Changelog": "https://github.com/M4kuq/retrieval-lab/blob/main/CHANGELOG.md",
}


def test_release_metadata_and_manifest_are_explicit() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    assert project["name"] == "retrieval-lab-sdk"
    assert project["version"] == "0.1.0rc1"
    assert project["readme"] == "docs/index.md"
    assert "Development Status :: 3 - Alpha" in project["classifiers"]
    assert project["urls"] == EXPECTED_URLS
    assert project["optional-dependencies"]["docs"] == ["mkdocs>=1.6,<2"]

    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "recursive-include benchmarks " in manifest
    assert all(
        f"include docs/{name}" in manifest
        for name in (
            "index.md",
            "tutorial.md",
            "demo.md",
            "answer-evaluation.md",
            "dataset-authoring.md",
            "faq.md",
            "api-minimum.md",
            "api-reference.md",
            "evaluation-spec.md",
            "glossary.md",
            "ci-regression.md",
            "benchmark.md",
            "release-notes-0.1.0rc1.md",
        )
    )
    assert "recursive-include notebooks *.ipynb" in manifest
    assert "recursive-include tools *.py" in manifest


def test_readme_install_guidance_uses_the_distribution_name() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    targets = re.findall(r"pip install\s+['\"]?([\w.-]+)", readme)
    assert targets
    assert all(target == "retrieval-lab-sdk" for target in targets)


def test_user_facing_text_uses_the_distribution_name() -> None:
    paths = [
        path for path in (ROOT / "docs").rglob("*.md") if path.name != "product-plan.md"
    ]
    paths += list((ROOT / "src").rglob("*.py"))
    wrong_name = re.compile(r"(?<![\w.-])retrieval[-_]lab\[")
    offenders = [
        str(path.relative_to(ROOT))
        for path in paths
        if wrong_name.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_readme_documents_both_chunking_strategies() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Chunking strategies", 1)[1].split("\n## ", 1)[0]
    for name in (
        "FixedSizeChunker",
        "recursive_characters",
        "SentenceBoundaryChunker",
        "sentence_boundary",
    ):
        assert name in section


def test_readme_quick_start_block_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Quick start", 1)[1]
    blocks = re.findall(r"```python\n(.*?)```", section, flags=re.DOTALL)
    assert blocks
    monkeypatch.chdir(tmp_path)
    exec(compile(blocks[0], "README.md quick start", "exec"), {})
    assert (tmp_path / "artifacts" / "result.json").is_file()


def test_index_python_snippets_run() -> None:
    text = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
    assert blocks
    for block in blocks:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            exec(compile(block, "docs/index.md", "exec"), {})
        assert stdout.getvalue().strip() == "1.0"


def test_runtime_version_matches_distribution_metadata() -> None:
    result = EvaluationRunner.quick_evaluate(
        documents=(Document(id="doc-1", text="retrieval quality"),),
        queries=(
            EvaluationQuery(
                id="query-1",
                query="retrieval",
                relevant_document_ids={"doc-1"},
            ),
        ),
        top_k=(1,),
    )
    runtime = result.manifest["runtime"]
    assert isinstance(runtime, dict)
    assert runtime["retrieval_lab_version"] == "0.1.0rc1"


def test_mkdocs_nav_is_user_facing_only() -> None:
    config = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    assert isinstance(config, dict)
    nav = config["nav"]
    paths = _nav_paths(nav)
    assert paths == {
        "index.md",
        "tutorial.md",
        "demo.md",
        "answer-evaluation.md",
        "dataset-authoring.md",
        "faq.md",
        "ci-regression.md",
        "api-minimum.md",
        "api-reference.md",
        "evaluation-spec.md",
        "glossary.md",
        "benchmark.md",
        "release-notes-0.1.0rc1.md",
    }
    assert (
        not {
            "issues-v0.1.md",
            "product-plan.md",
            "technical-design.md",
        }
        & paths
    )


def test_mkdocs_build_excludes_protected_documents(tmp_path: Path) -> None:
    site_dir = tmp_path / "site"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "mkdocs",
            "build",
            "--strict",
            "--site-dir",
            str(site_dir),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert (site_dir / "index.html").is_file()
    assert (site_dir / "benchmark" / "index.html").is_file()
    assert (site_dir / "demo" / "index.html").is_file()
    assert (site_dir / "answer-evaluation" / "index.html").is_file()
    assert (site_dir / "api-reference" / "index.html").is_file()
    generated = tuple(
        path.relative_to(site_dir).as_posix() for path in site_dir.rglob("*")
    )
    assert not any(
        any(
            forbidden in relative
            for forbidden in (
                "issues-v0.1",
                "product-plan",
                "technical-design",
                "release-checklist",
            )
        )
        or relative.startswith("adr/")
        for relative in generated
    )


def test_release_candidate_workflow_is_manual_and_read_only() -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "release-candidate.yml").read_text(
            encoding="utf-8"
        )
    )
    assert isinstance(workflow, dict)
    trigger = workflow.get("on", workflow.get(True))
    assert trigger == {"workflow_dispatch": None}
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["jobs"]["install"]["strategy"]["matrix"]["variant"] == [
        "core",
        "dense",
        "docs",
        "all",
    ]
    serialized = json.dumps(workflow, ensure_ascii=False).lower()
    for forbidden in ("pypi", "twine", "github release", "pages deploy", "secrets"):
        assert forbidden not in serialized


def test_release_workflow_is_tag_driven_and_uses_trusted_publishing() -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    )
    assert isinstance(workflow, dict)
    trigger = workflow.get("on", workflow.get(True))
    assert trigger == {"push": {"tags": ["v*"]}}
    assert workflow["permissions"] == {"contents": "read"}

    build = workflow["jobs"]["build"]
    build_steps = json.dumps(build["steps"], ensure_ascii=False)
    assert "GITHUB_REF_NAME" in build_steps
    assert "test_packaging.py" in build_steps
    assert "python -m build" in build_steps

    publish = workflow["jobs"]["publish"]
    assert publish["needs"] == "build"
    assert publish["permissions"] == {"id-token": "write"}
    assert publish["environment"]["name"] == "pypi"
    publish_steps = json.dumps(publish["steps"], ensure_ascii=False)
    assert "pypa/gh-action-pypi-publish" in publish_steps

    serialized = json.dumps(workflow, ensure_ascii=False).lower()
    for forbidden in ("password", "api_token", "secrets.", "twine"):
        assert forbidden not in serialized


def _declared_python_versions() -> set[str]:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return {
        classifier.rsplit(" ", 1)[-1]
        for classifier in pyproject["project"]["classifiers"]
        if classifier.startswith("Programming Language :: Python :: 3.")
    }


def test_ci_matrix_matches_declared_python_classifiers() -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    matrix = workflow["jobs"]["tests"]["strategy"]["matrix"]["python-version"]
    assert {str(version) for version in matrix} == _declared_python_versions()


def test_technical_design_lists_the_declared_python_versions() -> None:
    design = (ROOT / "docs" / "technical-design.md").read_text(encoding="utf-8")
    bullets = re.findall(r"^- Python (3\.\d+(?:、3\.\d+)*)$", design, re.MULTILINE)
    assert len(bullets) == 1
    assert set(bullets[0].split("、")) == _declared_python_versions()


def test_clean_build_artifacts_have_expected_content_and_metadata(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "dist"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--no-isolation",
            "--sdist",
            "--wheel",
            "--outdir",
            str(output_dir),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    wheel_paths = tuple(output_dir.glob("*.whl"))
    sdist_paths = tuple(output_dir.glob("*.tar.gz"))
    assert len(wheel_paths) == 1
    assert len(sdist_paths) == 1

    with zipfile.ZipFile(wheel_paths[0]) as wheel:
        wheel_names = tuple(wheel.namelist())
        _assert_safe_paths(wheel_names)
        package_names = tuple(name for name in wheel_names if ".dist-info/" not in name)
        assert package_names
        assert all(name.startswith("retrieval_lab/") for name in package_names)
        assert "retrieval_lab/py.typed" in wheel_names
        assert any(name.endswith("/licenses/LICENSE") for name in wheel_names)
        metadata_name = next(name for name in wheel_names if name.endswith("METADATA"))
        metadata = email.message_from_bytes(wheel.read(metadata_name))
        assert metadata["Name"] == "retrieval-lab-sdk"
        assert metadata["Version"] == "0.1.0rc1"
        description = metadata.get_payload(decode=True)
        assert isinstance(description, bytes)
        description_text = description.decode("utf-8")
        assert "pip install retrieval-lab-sdk" in description_text
        assert 'pip install retrieval-lab"' not in description_text
        assert "CLI under development" not in description_text
        assert "Development Status :: 3 - Alpha" in metadata.get_all("Classifier", [])
        project_urls = dict(
            item.split(", ", maxsplit=1) for item in metadata.get_all("Project-URL", [])
        )
        assert project_urls == EXPECTED_URLS
        entry_points_name = next(
            name for name in wheel_names if name.endswith("entry_points.txt")
        )
        entry_points = wheel.read(entry_points_name).decode("utf-8")
        assert "retrieval-lab = retrieval_lab.cli.app:main" in entry_points
        assert not any(
            name.startswith(("docs/", "examples/", "tests/", "tools/", "notebooks/"))
            for name in package_names
        )

    with tarfile.open(sdist_paths[0], mode="r:gz") as sdist:
        sdist_names = tuple(member.name for member in sdist.getmembers())
        _assert_safe_paths(sdist_names)
        prefix = sdist_names[0].split("/", maxsplit=1)[0]
        for relative in (
            "docs/index.md",
            "docs/benchmark.md",
            "docs/demo.md",
            "docs/answer-evaluation.md",
            "docs/release-notes-0.1.0rc1.md",
            "examples/evaluation.jsonl",
            "examples/beir-mini/corpus.jsonl",
            "examples/beir-mini/queries.jsonl",
            "examples/beir-mini/qrels/test.tsv",
            "examples/streamlit_demo.py",
            "notebooks/japanese_bm25_tutorial.ipynb",
            "tools/generate_tutorial_notebook.py",
        ):
            assert f"{prefix}/{relative}" in sdist_names
        assert not any(
            name in sdist_names
            for name in (
                f"{prefix}/README.md",
                f"{prefix}/docs/product-plan.md",
                f"{prefix}/docs/technical-design.md",
                f"{prefix}/docs/issues-v0.1.md",
                f"{prefix}/docs/release-checklist.md",
            )
        )
        assert not any(
            PurePosixPath(name).name.lower() in {".env", "id_rsa", "credentials"}
            for name in sdist_names
        )


def test_built_wheel_runs_the_quickstart_and_cli_from_an_isolated_install(
    tmp_path: Path,
) -> None:
    dist_dir = tmp_path / "dist"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--no-isolation",
            "--wheel",
            "--outdir",
            str(dist_dir),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    (wheel_path,) = dist_dir.glob("*.whl")
    bootstrap_dir = tmp_path / "bootstrap"
    subprocess.run(
        [sys.executable, "-m", "venv", str(bootstrap_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    if os.name == "nt":
        bootstrap_python = bootstrap_dir / "Scripts" / "python.exe"
    else:
        bootstrap_python = bootstrap_dir / "bin" / "python"
    site_dir = tmp_path / "site"
    subprocess.run(
        [
            str(bootstrap_python),
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-index",
            "--target",
            str(site_dir),
            str(wheel_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = pyproject["project"]["version"]

    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(site_dir), sysconfig.get_paths()["purelib"])
    )
    script_candidates = (
        site_dir / "bin" / "retrieval-lab",
        site_dir / "bin" / "retrieval-lab.exe",
        site_dir / "Scripts" / "retrieval-lab.exe",
        site_dir / "Scripts" / "retrieval-lab",
    )
    script = next(
        (candidate for candidate in script_candidates if candidate.is_file()), None
    )
    assert script is not None
    scripted = subprocess.run(
        [str(script), "--version"],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    assert scripted.stdout.strip() == f"retrieval-lab {version}"

    index_text = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", index_text, flags=re.DOTALL)
    assert blocks
    driver = tmp_path / "wheel_smoke_driver.py"
    driver.write_text(
        "import sys\n\n"
        "import retrieval_lab\n"
        "from retrieval_lab.cli.app import main\n\n"
        "assert retrieval_lab.__file__.startswith(sys.argv[1])\n\n"
        + "\n".join(blocks)
        + "\n\ntry:\n"
        "    main(['--version'])\n"
        "except SystemExit as error:\n"
        "    assert error.code == 0, error.code\n"
        "else:\n"
        "    raise AssertionError('CLI --version did not exit')\n"
        "print('WHEEL_SMOKE_OK')\n",
        encoding="utf-8",
    )
    driven = subprocess.run(
        [sys.executable, str(driver), str(site_dir)],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "1.0" in driven.stdout
    assert f"retrieval-lab {version}" in driven.stdout
    assert "WHEEL_SMOKE_OK" in driven.stdout


def test_a_wheel_can_be_built_from_the_sdist(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--no-isolation",
            "--sdist",
            "--outdir",
            str(dist_dir),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    (sdist_path,) = dist_dir.glob("*.tar.gz")
    extracted = tmp_path / "extracted"
    with tarfile.open(sdist_path, mode="r:gz") as sdist:
        sdist.extractall(extracted, filter="data")
    (project_dir,) = extracted.iterdir()
    wheel_dir = tmp_path / "wheel-from-sdist"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--no-isolation",
            "--wheel",
            "--outdir",
            str(wheel_dir),
        ],
        cwd=project_dir,
        check=True,
        capture_output=True,
        text=True,
    )
    (wheel_path,) = wheel_dir.glob("*.whl")
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    with zipfile.ZipFile(wheel_path) as wheel:
        wheel_names = tuple(wheel.namelist())
        assert "retrieval_lab/py.typed" in wheel_names
        metadata_name = next(name for name in wheel_names if name.endswith("METADATA"))
        metadata = email.message_from_bytes(wheel.read(metadata_name))
        assert metadata["Name"] == "retrieval-lab-sdk"
        assert metadata["Version"] == pyproject["project"]["version"]


def _nav_paths(value: object) -> set[str]:
    if isinstance(value, list):
        paths: set[str] = set()
        for item in value:
            paths.update(_nav_paths(item))
        return paths
    if isinstance(value, dict):
        paths: set[str] = set()
        for item in value.values():
            paths.update(_nav_paths(item))
        return paths
    if isinstance(value, str):
        return {value}
    return set()


def _assert_safe_paths(names: tuple[str, ...]) -> None:
    for name in names:
        path = PurePosixPath(name)
        assert not path.is_absolute()
        assert ".." not in path.parts
