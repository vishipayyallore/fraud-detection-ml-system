"""The Python CI workflow must run the checks this repo relies on, with a locked install and a pinned uv."""

import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "ci-python.yml"


@pytest.fixture(scope="module")
def workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def steps(workflow) -> list[dict]:
    return workflow["jobs"]["python"]["steps"]


def run_commands(steps: list[dict]) -> str:
    return "\n".join(step.get("run", "") for step in steps)


def test_it_runs_on_pushes_to_main_and_work_branches_pull_requests_and_by_hand(workflow):
    triggers = workflow.get("on", workflow.get(True))  # PyYAML reads the bare key `on` as the boolean True
    assert set(triggers["push"]["branches"]) == {"main", "swamy/**"}
    assert triggers["pull_request"]["branches"] == ["main"]
    assert "workflow_dispatch" in triggers


def test_it_has_read_only_permissions(workflow):
    assert workflow["permissions"] == {"contents": "read"}


def test_it_installs_the_locked_dependencies_including_dev_tools(steps):
    assert "uv sync --locked --all-groups" in run_commands(steps)


def test_it_lints_and_tests_with_the_module_form(steps):
    commands = run_commands(steps)
    assert "uv run ruff check ." in commands
    assert "uv run python -m pytest -q" in commands  # the module form: console launchers can be blocked on Windows


def test_it_fails_when_requirements_txt_drifts_from_the_lock(steps):
    commands = run_commands(steps)
    assert "uv export --format requirements-txt --no-dev --no-hashes --no-emit-project --locked" in commands
    assert "git diff --exit-code requirements.txt" in commands


def test_uv_is_pinned_to_a_version_not_latest(steps):
    uv_step = next(step for step in steps if str(step.get("uses", "")).startswith("astral-sh/setup-uv"))
    version = str(uv_step["with"]["version"])
    assert version != "latest" and version.count(".") == 2


def test_python_comes_from_the_repo_version_file(steps):
    python_step = next(step for step in steps if str(step.get("uses", "")).startswith("actions/setup-python"))
    assert python_step["with"]["python-version-file"] == ".python-version"
    assert (ROOT / ".python-version").is_file()


def test_the_lint_config_leaves_out_the_unverified_groundwork_folder():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "docs/02-groundwork" in config["tool"]["ruff"]["extend-exclude"]
