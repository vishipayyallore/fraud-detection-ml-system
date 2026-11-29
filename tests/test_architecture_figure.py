"""The architecture figure is drawn by code so the report can be regenerated; it must produce a real image."""

from pathlib import Path

from pypdf import PdfReader  # noqa: F401  (ensures the report toolchain is installed alongside the figure tool)

from tools.pyscripts.make_architecture import STAGES, draw_architecture


def test_the_figure_is_written_and_non_trivial(tmp_path: Path):
    path = draw_architecture(tmp_path / "architecture.png")
    assert path.is_file() and path.stat().st_size > 10_000


def test_every_project_component_appears_as_a_stage():
    labels = " ".join(label for label, *_ in STAGES).lower()
    for component in ("data_pipeline", "train", "artifacts", "fastapi", "scorer", "predict_batch", "drift", "benchmark"):
        assert component in labels
