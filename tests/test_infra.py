"""Tests for infra/: the service Containerfile, its ignore file and the run.ps1 helper.

run.ps1 finds the repo root from its own location, so each test copies it into a temporary tree. `podman` is replaced
by a stub that records its arguments, so no container starts and no image is pulled.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CONTAINERFILE = ROOT / "infra" / "Containerfile"
CONTAINERIGNORE = ROOT / ".containerignore"
RUN_PS1 = ROOT / "infra" / "run.ps1"
IMAGE = "mini-fraud-service:latest"

PODMAN_STUB = """\
import json
import os
import sys

with open(os.environ["PODMAN_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
sys.exit(int(os.environ.get("PODMAN_EXIT", "0")))
"""

needs_pwsh = pytest.mark.skipif(
    sys.platform != "win32" or not shutil.which("pwsh"), reason="run.ps1 tests need Windows and PowerShell 7"
)


# --- Containerfile and ignore file ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def instructions() -> list[str]:
    lines = CONTAINERFILE.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]


def test_the_image_starts_from_the_uv_python_base_matching_the_repo_python(instructions):
    version = (ROOT / ".python-version").read_text(encoding="utf-8").strip()
    assert instructions[0] == f"FROM ghcr.io/astral-sh/uv:python{version}-bookworm-slim"


def test_dependencies_are_installed_from_the_lock_without_dev_tools(instructions):
    assert any(line.startswith("RUN") and "uv sync --locked --no-dev" in line for line in instructions)


def test_the_openmp_runtime_that_lightgbm_loads_is_installed_before_the_python_packages(instructions):
    # Found by running the image: the slim base has no libgomp.so.1, so importing lightgbm fails with an OSError.
    install = next(index for index, line in enumerate(instructions) if "apt-get install" in line and "libgomp1" in line)
    sync = next(index for index, line in enumerate(instructions) if "uv sync" in line)
    assert install < sync
    assert "--no-install-recommends" in instructions[install] and "rm -rf /var/lib/apt/lists" in instructions[install]


def test_the_manifests_are_copied_before_the_source_for_layer_caching(instructions):
    copies = [line for line in instructions if line.startswith("COPY")]
    manifest = next(index for index, line in enumerate(copies) if "pyproject.toml" in line and "uv.lock" in line)
    source = next(index for index, line in enumerate(copies) if "serving" in line)
    assert manifest < source


def test_only_the_service_code_is_copied_not_the_whole_repo(instructions):
    copies = [line for line in instructions if line.startswith("COPY")]
    assert not any(line.split()[1] in (".", "./") for line in copies)
    assert any("src" in line for line in copies) and any("serving" in line for line in copies)
    assert not any(word in line for line in copies for word in ("data", "artifacts", "reports", ".venv"))


def test_artifacts_are_read_from_a_mounted_folder_not_baked_in(instructions):
    assert "ENV ARTIFACT_DIR=/app/artifacts" in instructions
    assert not any(line.startswith("COPY") and "artifacts" in line for line in instructions)


def test_the_service_listens_on_all_interfaces_on_port_8000(instructions):
    command = next(line for line in instructions if line.startswith("CMD"))
    assert json.loads(command[len("CMD") :].strip()) == [
        "python", "-m", "uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000",
    ]  # fmt: skip
    assert "EXPOSE 8000" in instructions


def test_no_credentials_are_baked_into_the_image():
    text = CONTAINERFILE.read_text(encoding="utf-8").lower()
    assert "kaggle" not in text and "token" not in text


def test_the_ignore_file_keeps_data_models_environments_and_history_out_of_the_build_context():
    entries = {line.strip().rstrip("/") for line in CONTAINERIGNORE.read_text(encoding="utf-8").splitlines()}
    assert {".venv", ".git", "data", "artifacts", "reports", "docs", "tests"} <= entries


# --- run.ps1 ---------------------------------------------------------------------------------------------------------


@dataclass
class Result:
    returncode: int
    output: str
    calls: list[list[str]]


@pytest.fixture
def harness(tmp_path: Path):
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "podman_stub.py").write_text(PODMAN_STUB, encoding="utf-8")
    (stub / "podman.cmd").write_text(f'@"{sys.executable}" "%~dp0podman_stub.py" %*\r\n', encoding="ascii")
    root = tmp_path / "repo"
    (root / "infra").mkdir(parents=True)
    shutil.copyfile(RUN_PS1, root / "infra" / "run.ps1")
    log = tmp_path / "calls.log"
    home = tmp_path / "home"
    home.mkdir()

    def run(*arguments: str, podman_exit: int = 0, kaggle: bool = False) -> Result:
        log.write_text("", encoding="utf-8")
        if kaggle:
            (home / ".kaggle").mkdir(exist_ok=True)
        elif (home / ".kaggle").exists():
            shutil.rmtree(home / ".kaggle")
        environment = {
            **os.environ,
            "PATH": f"{stub}{os.pathsep}{os.environ['PATH']}",
            "PODMAN_LOG": str(log),
            "PODMAN_EXIT": str(podman_exit),
            "USERPROFILE": str(home),
            "HOME": str(home),
        }
        completed = subprocess.run(
            ["pwsh", "-NoProfile", "-File", str(root / "infra" / "run.ps1"), *arguments],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=environment,
        )
        calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line]
        return Result(completed.returncode, completed.stdout + completed.stderr, calls)

    run.root = root  # type: ignore[attr-defined]
    run.home = home  # type: ignore[attr-defined]
    return run


@needs_pwsh
def test_the_script_has_a_utf8_bom_so_windows_powershell_reads_it_correctly():
    assert RUN_PS1.read_bytes().startswith(b"\xef\xbb\xbf")


@needs_pwsh
def test_the_script_parses_without_errors():
    command = (
        "$errors = $null; [System.Management.Automation.Language.Parser]::ParseFile("
        f"'{RUN_PS1}', [ref]$null, [ref]$errors) | Out-Null; exit $errors.Count"
    )
    assert subprocess.run(["pwsh", "-NoProfile", "-Command", command]).returncode == 0


@needs_pwsh
def test_build_builds_the_service_image_from_the_containerfile(harness):
    result = harness("build")
    call = result.calls[-1]
    assert result.returncode == 0 and call[0] == "build"
    assert call[call.index("-t") + 1] == IMAGE
    # The default podman-machine bridge network fails to start on this machine, including for the RUN steps of a build.
    assert call[call.index("--network") + 1] == "host"
    assert call[call.index("-f") + 1].replace("\\", "/").endswith("infra/Containerfile")
    assert call[-1] == str(harness.root)  # the context is the repo root, where .containerignore lives


@needs_pwsh
def test_serve_runs_the_image_with_host_networking_and_read_only_artifacts(harness):
    (harness.root / "artifacts").mkdir()
    result = harness("serve")
    call = result.calls[-1]
    assert result.returncode == 0 and call[:4] == ["run", "--rm", "--network", "host"]
    assert f"{harness.root}\\artifacts:/app/artifacts:ro,Z" in call or f"{harness.root}/artifacts:/app/artifacts:ro,Z" in call
    assert call[-1] == IMAGE  # the image's own CMD starts uvicorn
    assert not any(":/workspace" in part for part in call)  # the service image is self-contained


@needs_pwsh
def test_serve_refuses_to_start_without_trained_artifacts(harness):
    result = harness("serve")
    assert result.returncode == 1 and result.calls == []
    assert "src.train" in result.output


@needs_pwsh
def test_test_syncs_the_locked_dev_environment_into_a_volume_and_runs_pytest(harness):
    result = harness("test")
    call = result.calls[-1]
    assert f"{harness.root}:/workspace:Z" in call
    assert "mini-fraud-venv:/opt/venv" in call and "UV_PROJECT_ENVIRONMENT=/opt/venv" in call
    command = call[-1]
    assert "uv sync --locked --all-groups" in command and "uv run python -m pytest -q" in command


@needs_pwsh
def test_train_fetches_the_data_and_trains_inside_the_container(harness):
    result = harness("train")
    command = result.calls[-1][-1]
    assert "uv run python -m src.data_pipeline" in command
    assert "uv run python -m src.train --figures reports/figures" in command


@needs_pwsh
def test_train_mounts_the_kaggle_folder_read_only_when_it_exists(harness):
    result = harness("train", kaggle=True)
    assert f"{harness.home}\\.kaggle:/root/.kaggle:Z,ro" in result.calls[-1] or any(
        part.endswith(".kaggle:/root/.kaggle:Z,ro") for part in result.calls[-1]
    )


@needs_pwsh
def test_train_warns_and_mounts_nothing_when_there_is_no_kaggle_folder(harness):
    result = harness("train", kaggle=False)
    assert not any("/root/.kaggle" in part for part in result.calls[-1])
    assert "Kaggle" in result.output


@needs_pwsh
def test_shell_is_interactive(harness):
    call = harness("shell").calls[-1]
    assert "-it" in call and call[-1] == "bash"


@needs_pwsh
def test_the_podman_exit_code_is_the_scripts_exit_code(harness):
    assert harness("build", podman_exit=3).returncode == 3


@needs_pwsh
def test_an_unknown_action_is_rejected_without_calling_podman(harness):
    result = harness("deploy")
    assert result.returncode != 0 and result.calls == []
