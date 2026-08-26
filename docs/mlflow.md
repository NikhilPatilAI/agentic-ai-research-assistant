# MLflow

MLflow tracks experiments and benchmark artifacts; LangSmith continues to trace application/LLM execution.

Local server:

```powershell
docker compose up mlflow
# or
mlflow ui --backend-store-uri .\mlruns --port 5000
```

Set `MLFLOW_ENABLED=true`, `MLFLOW_TRACKING_URI=http://localhost:5000`, and `MLFLOW_EXPERIMENT_NAME=agentic-research-assistant`. Benchmark commands create runs automatically. Logged parameters exclude names containing key, secret, token, password, or credential. Private document content is not logged by the tracker.

Automated tests use a temporary local MLflow file store and verify that a run and metric can be read back.

Verified local experiment ID: `618939390069575425`. Finished run IDs are recorded in each `evaluation/results/*.json` artifact. The local `mlruns/` store is intentionally gitignored.
