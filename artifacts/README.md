# Artifacts

This folder receives the trained model. The files are never committed: `.gitignore` ignores everything here except this
README, because a result that cannot be rebuilt from code and a fixed seed is not a result (rule `03-data-and-models`).

Rebuild them (about 90 seconds on my machine) with:

```bash
uv run python -m src.data_pipeline
uv run python -m src.train --figures reports/figures
```

Training writes two files here:

| File | Content |
| --- | --- |
| `model.joblib` | The fitted pipeline: median imputation, standardisation and the selected model, saved together |
| `model_card.json` | Selected model and parameters, decision threshold, feature list, seed, data SHA-256, split counts, validation and test metrics, candidate table and library versions |

A joblib file can run code when it is opened, so load only files this project wrote.
