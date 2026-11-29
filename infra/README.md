# Container setup (Podman)

The handout calls containerization optional. I built it anyway, with Podman
because that is what I have. The setup follows
the pattern of the Apex project's `infra/` folder (host networking, named
volumes for the environment, a PowerShell
helper, a stubbed-podman test), adapted from a developer image to a service
image.

## What is here

| File | Purpose |
| --- | --- |
| `infra/Containerfile` | Locked production image |
| `.containerignore` | Excludes data, models and environments |
| `infra/run.ps1` | Build, test, train, serve and shell |

The trained model is not baked into the image. `train` rebuilds it from code,
and `serve` mounts `artifacts/`
read-only, so one image works with any trained artifacts and no result lives
only inside an image.

## Prerequisites

A running Podman machine:

```powershell
podman machine list    # STATE should read "Currently running"
podman info            # must answer, not "unable to connect to Podman socket"
```

If the machine is listed as running but `podman info` is refused on a
`127.0.0.1` port, restart it with
`podman machine stop`, then `podman machine start`.

## Quick start

From the repository root, in PowerShell:

```powershell
.\infra\run.ps1 build
.\infra\run.ps1 test
.\infra\run.ps1 train
.\infra\run.ps1 serve    # API on http://127.0.0.1:8000
```

Then, from another terminal: `curl.exe http://127.0.0.1:8000/health`, and the
`curl.exe -X POST` example from the main README.
Stop the service with `Ctrl+C`; if the container survives, `podman ps` and
`podman stop <name>` end it.

`train` mounts `$HOME\.kaggle` when it exists. It is needed only for missing data.
`test`, `train` and `shell` keep the Linux environment in the named volume
`mini-fraud-venv` and `mini-fraud-uv-cache` keep Windows `.venv` untouched.

## What I verified on 14 November 2026

| Check | Result |
| --- | --- |
| `build` | Image built in about 35 s |
| `serve` with native artifacts | `/health` and model matched |
| Container against native service | 200 rows: no differences |
| Malformed request (negative amount) | 422 from both |
| `test` inside the container | 137 passed, 12 skipped |
| Latency, 1,000 HTTP requests | p50 51.4, p95 59.1, p99 64.1 ms |

In `reports/benchmark_container.json` only the `online` part measures the
container: the batch part of the script runs on
the Windows side. The container's latency is about four times the native 12.6 ms
p50. I did not investigate why; the extra
hop from Windows through WSL2 port forwarding is a candidate, not a finding.

`tests/test_infra.py` checks the files against stubbed `podman`.
The `run.ps1` tests need Windows and PowerShell 7.

## Things I found by running it

- **`libgomp.so.1` is missing from the slim base image.** LightGBM loads the
  OpenMP runtime, so the service failed to start
  with an `OSError` until the Containerfile installed `libgomp1`. A test now
  guards that line.
- **Host networking is needed for `podman build` too.** The default bridge
  network (netavark and nftables) fails on this
  machine, including for the `RUN` steps of a build, so `run.ps1` always passes
  `--network host`.

## Troubleshooting

- **`netavark ... nftables error`**: a podman command ran without `--network
  host`. Use `run.ps1`, or add the flag.
- **`ERR_CONNECTION_REFUSED` on `localhost:8000`**: WSL's port forwarding is
  IPv4-only. Use `http://127.0.0.1:8000`.
- **A script parse error mentioning `&&` from a plain terminal**: `run.ps1` must
  keep its UTF-8 byte-order mark; a test
  checks it.
- **Slow first `test` or `train`**: the first run downloads the dependencies
  into the volumes; later runs are fast.
  `podman volume rm mini-fraud-venv mini-fraud-uv-cache` gives a clean slate.
- **The image is not a deployment recipe.** It runs one process with no TLS,
  authentication or scaling, which the
  assignment does not ask for.
