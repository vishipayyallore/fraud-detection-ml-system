<#
.SYNOPSIS
  Helper commands for the Podman container setup of the fraud-detection project (see infra/README.md).

.DESCRIPTION
  The service image (infra/Containerfile) holds the locked production dependencies and the service code. The trained model
  is never baked in: `train` rebuilds it from code on the bind-mounted repo, and `serve` mounts artifacts/ read-only.
  The container's own Linux virtual environment lives in a named volume, so it never touches the native Windows .venv.

.PARAMETER Action
  build  - build the service image "mini-fraud-service" from infra/Containerfile
  test   - uv sync (locked, all groups) then python -m pytest -q, on the bind-mounted repo
  train  - fetch the data if it is missing, then train and write artifacts/ and reports/figures (needs a Kaggle
           folder only when data/creditcard.csv does not exist yet)
  serve  - run the API from the image on port 8000, with artifacts/ mounted read-only
  shell  - open an interactive shell in the same dev container, for debugging

.NOTES
  Every action returns podman's exit code. Host networking is used because the default podman-machine bridge network
  fails to start on this machine; with it the API is reachable at http://127.0.0.1:8000 (use 127.0.0.1, not localhost).

.EXAMPLE
  .\infra\run.ps1 build
  .\infra\run.ps1 test
  .\infra\run.ps1 train
  .\infra\run.ps1 serve
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("build", "test", "train", "serve", "shell")]
    [string]$Action
)

$RepoRoot = (Resolve-Path "$PSScriptRoot\..").Path
$ImageTag = "mini-fraud-service:latest"
$CacheVolume = "mini-fraud-uv-cache"
$VenvVolume = "mini-fraud-venv"
$KaggleDir = Join-Path $HOME ".kaggle"

# Arguments for the dev actions (test, train, shell): the repo is bind-mounted, never copied, so models, figures and data
# land back on the Windows filesystem. The image runs the service as an unprivileged user, so these run as root to let
# uv write its cache and environment volumes. UV_PROJECT_ENVIRONMENT keeps the Linux environment out of the repo;
# UV_LINK_MODE=copy silences uv's hardlink warning (the cache and the environment are different volumes).
$DevArgs = @(
    "--rm"
    "--network", "host"
    "--user", "root"
    "-v", "${RepoRoot}:/workspace:Z"
    "-v", "${CacheVolume}:/root/.cache/uv"
    "-v", "${VenvVolume}:/opt/venv"
    "-e", "UV_PROJECT_ENVIRONMENT=/opt/venv"
    "-e", "UV_LINK_MODE=copy"
    "-w", "/workspace"
)

switch ($Action) {
    "build" {
        # The context is the repo root, where .containerignore keeps data, models and history out of it.
        # --network host: the default bridge network fails to start here, and the RUN steps need the network to install.
        podman build --network host -t $ImageTag -f "$PSScriptRoot\Containerfile" $RepoRoot
    }
    "test" {
        podman run @DevArgs $ImageTag sh -c "uv sync --locked --all-groups --quiet && uv run python -m pytest -q"
    }
    "train" {
        $TrainArgs = $DevArgs
        if (Test-Path $KaggleDir) {
            $TrainArgs += @("-v", "${KaggleDir}:/root/.kaggle:Z,ro")
        }
        else {
            Write-Warning "No Kaggle folder found at $KaggleDir. The data download will fail unless data/creditcard.csv already exists."
        }
        podman run @TrainArgs $ImageTag sh -c "uv sync --locked --all-groups --quiet && uv run python -m src.data_pipeline && uv run python -m src.train --figures reports/figures"
    }
    "serve" {
        $ArtifactsDir = Join-Path $RepoRoot "artifacts"
        if (-not (Test-Path $ArtifactsDir)) {
            Write-Error "artifacts/ does not exist. Run .\infra\run.ps1 train (or uv run python -m src.train) first."
            exit 1
        }
        podman run --rm --network host -v "${ArtifactsDir}:/app/artifacts:ro,Z" $ImageTag
    }
    "shell" {
        podman run -it @DevArgs $ImageTag bash
    }
}

exit $LASTEXITCODE
