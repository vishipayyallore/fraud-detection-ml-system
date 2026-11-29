# Artifacts

This folder receives the trained model. The files are never committed:
`.gitignore` ignores everything here except this
README, because a result that cannot be rebuilt from code and a fixed seed is
not a result (rule `03-data-and-models`).

Rebuild them (about 90 seconds on my machine) with:

```bash
uv run python -m src.data_pipeline
uv run python -m src.train --figures reports/figures
```

Training writes two files here:

| File | Content |
| --- | --- |
| `model.joblib` | Fitted imputer, scaler and model |
| `model_card.json` | Model, threshold, features, seed, data hash and metrics |

A joblib file can run code when it is opened, so load only files this project
wrote.
