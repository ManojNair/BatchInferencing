# AML Batch Endpoint Monitoring — Code Companion

This is the hands-on companion to [AMLBatchEndpointMonitoring.md](AMLBatchEndpointMonitoring.md). The conceptual doc explains *why* batch monitoring works the way it does (Parts 1–6); this file walks through *how*, one step at a time, with runnable samples you can show a customer.

The running example is a **fraud classification** model. The one thread that ties every step together is the correlation key — `transaction_id` — the Part 3 "unsung hero." It appears in *every* artefact below. If you take one thing from this file, take that.

> **Versioning caveat (from Part 6, repeated because it matters):** the `azure-ai-ml` SDK classes and the monitor YAML field names below match the GA monitoring surface at time of writing, but they *do* shift between API versions. Validate against current Microsoft Learn (`Monitor models in production` / `azureml.entities` monitoring reference) before you run this in front of a customer.

## The end-to-end picture first

Before any code, here is the whole pipeline. Each numbered box maps to a section below. Read this once, then the individual steps will feel like zooming into a part of a machine you already understand.

```mermaid
flowchart TD
    A["1. Batch job runs<br/>score.py"] -->|returns| B[Business predictions to caller]
    A -->|captures side-channel| C["Parquet rows:<br/>features + prediction + probability<br/>+ model_version + scored_at + transaction_id"]
    C --> D[("2. batch_scoring_production<br/>(data asset)")]
    R[("model_training_reference")] -.baseline.-> P
    G[("batch_ground_truth")] -.late labels, join on transaction_id.-> P
    D --> P["4. Preprocessing component<br/>raw Parquet → windowed MLTable"]
    P --> M1["5. Drift + Data Quality monitor<br/>daily schedule"]
    P --> M2["6. Model Performance monitor<br/>weekly, offset for late labels"]
    M1 -->|threshold breach| E["7. Event Grid"]
    M2 -->|threshold breach| E
    E --> AG[Azure Monitor action group]
    AG --> N[Email / webhook / retraining]
```

The three boxes people most often get wrong — and the three you specifically asked to have explained in depth — are:

- **Step 1**, where the job code writes the data out (the "capture" arrow).
- **Step 4**, the preprocessing component that turns raw capture into an MLTable.
- **Steps 5 & 6**, the scheduled monitors that wake up and actually compute drift and accuracy.

Each of those gets an extended "what is happening and why" walkthrough below.

## Prerequisites

Install once:

```bash
pip install azure-ai-ml azure-identity mlflow pandas pyarrow
```

Establish a client that every snippet reuses:

```python
# common.py — shared Azure ML client used by all the snippets below
from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential

ml_client = MLClient(
    credential=DefaultAzureCredential(),
    subscription_id="<SUBSCRIPTION_ID>",
    resource_group_name="<RESOURCE_GROUP>",
    workspace_name="<AML_WORKSPACE>",
)
```

---

## Step 1 — The scoring job: writing the data out for monitoring

### What this step is doing, and why

This is the single most important idea in batch monitoring, so it's worth slowing right down.

When an Azure ML batch deployment runs, it calls two functions in your scoring script. `init()` runs **once per worker process** when the job starts — that's where you load the model, because loading it once and reusing it is far cheaper than reloading per record. Then `run(mini_batch)` runs **once per mini-batch** — Azure ML hands you a list of file paths, you score them, and you return the result.

The default contract only asks you to **return predictions**. That return value is the *business answer* — what the customer actually called the endpoint for. For an online (real-time) endpoint, Azure ML's built-in data collector would *also* quietly record every input and output for you, so monitoring just works. **Batch endpoints have no such collector.** That is the entire gap.

So in `run()` we do two distinct things with the same scored records:

1. **Return** the business predictions (the normal contract).
2. **Write a second copy to storage** — a "side-channel" — that is shaped for monitoring: the input features, the prediction, the probability, the model version, a timestamp, and the `transaction_id`. This is the homework the online collector does for free.

Why those specific extra columns?

- **Input features** → so the drift monitor can compare *today's* feature distribution to the training baseline (data drift).
- **Prediction + probability** → so the monitor can detect prediction drift *without* needing labels (your early-warning signal).
- **`model_version`** → so when you run two models side by side, or roll forward, you can slice every metric by which model produced it.
- **`scored_at` timestamp** → so the monitor can ask for "only rows scored between X and Y" (this is what the preprocessing component filters on in Step 4).
- **`transaction_id`** → so that months later, when the real fraud outcome is confirmed, you can **join** the outcome back to the exact prediction. No ID, no join, no accuracy. Ever.

### Why Parquet, and why "as a dataset / MLTable"

The capture is written as **Parquet**, not CSV, for three practical reasons: it is columnar (the monitor reads a few columns out of many efficiently), it preserves data types (an `int` stays an `int`, a timestamp stays a timestamp — CSV would force everything back to strings and corrupt drift statistics), and it compresses well for the volumes batch jobs produce.

A subtle but important point on terminology: each `run()` call writes **its own** Parquet file (named with a random suffix) into the capture folder. We deliberately do **not** try to write a single shared file — multiple workers run in parallel, and concurrent writes to one file would corrupt it. The *folder of Parquet files* is the dataset. In Step 2 we register that folder as an Azure ML **data asset**, and in Step 4 the preprocessing component reads all the files in the folder and emits a single clean **MLTable** (Azure ML's tabular dataset format that the monitor understands). So the flow is: many small Parquet files (Step 1) → registered folder asset (Step 2) → one MLTable per time window (Step 4).

### The code

```python
# score.py — batch scoring entry script that ALSO captures data for monitoring
import os
import uuid
import datetime as dt
from pathlib import Path

import mlflow
import pandas as pd

# Feature columns the model expects. Keep this list in one place so the
# captured data and the monitor reference share an identical schema.
FEATURE_COLUMNS = [
    "amount", "merchant_category", "hour_of_day",
    "days_since_last_txn", "country_risk_score", "is_foreign",
]


def init():
    """Called ONCE per worker process when the deployment starts."""
    global model, model_version, capture_dir

    # AZUREML_MODEL_DIR points at the registered model's mounted folder.
    # Load the model here (once) — never inside run(), which is per-mini-batch.
    model_path = os.path.join(os.environ["AZUREML_MODEL_DIR"], "model")
    model = mlflow.pyfunc.load_model(model_path)

    # Stamp every captured row with the model version so drift/perf can be
    # sliced per model (Part 3: bookkeeping). Surfaced via env at deploy time.
    model_version = os.environ.get("MODEL_VERSION", "unknown")

    # The folder we write captured Parquet to. In a real deployment this is
    # routed to the datastore path that the production data asset points at.
    capture_dir = os.environ.get("AZUREML_BI_OUTPUT_PATH", "outputs")
    Path(capture_dir).mkdir(parents=True, exist_ok=True)


def run(mini_batch):
    """Called ONCE per mini-batch. `mini_batch` is a list of file paths."""
    results = []          # business answer returned to the caller
    captured_frames = []  # monitoring side-channel written to storage

    for file_path in mini_batch:
        df = _read_any(file_path)

        # If the upstream data already carries a stable business key, USE IT.
        # Only mint a UUID as a last resort — a real business key is strongly
        # preferred because ground truth (Step 6) must join on this exact value.
        if "transaction_id" not in df.columns:
            df["transaction_id"] = [str(uuid.uuid4()) for _ in range(len(df))]

        features = df[FEATURE_COLUMNS]

        # predict_proba-style output via MLflow; fall back to predict().
        proba = _predict_proba(features)
        prediction = (proba >= 0.5).astype(int)

        # ---- The monitoring payload: features + outputs + bookkeeping ----
        # This is the "write the data to a dataset" step. Every column here
        # exists for a monitoring reason (see the explanation above).
        captured = features.copy()
        captured["transaction_id"] = df["transaction_id"].values
        captured["prediction"] = prediction
        captured["probability"] = proba
        captured["model_version"] = model_version
        captured["scored_at"] = dt.datetime.utcnow().isoformat()
        captured_frames.append(captured)

        # ---- The business result returned to whoever called the endpoint ----
        out = df[["transaction_id"]].copy()
        out["prediction"] = prediction
        out["probability"] = proba
        results.append(out)

    # Persist this mini-batch's captured rows as ONE uniquely-named Parquet file.
    # Unique name => safe for parallel workers; the FOLDER is the dataset.
    if captured_frames:
        batch_id = uuid.uuid4().hex[:8]
        pd.concat(captured_frames, ignore_index=True).to_parquet(
            os.path.join(capture_dir, f"capture_{batch_id}.parquet"), index=False
        )

    return pd.concat(results, ignore_index=True)


def _read_any(file_path: str) -> pd.DataFrame:
    if file_path.endswith(".parquet"):
        return pd.read_parquet(file_path)
    return pd.read_csv(file_path)


def _predict_proba(features: pd.DataFrame):
    pred = model.predict(features)
    # MLflow pyfunc may return a 1-D label array or a 2-D proba matrix.
    if getattr(pred, "ndim", 1) == 2:
        return pred[:, 1]
    return pred
```

The line to land at the whiteboard: the **return value** is the business answer; the **Parquet written to `capture_dir`** is the monitoring side-channel. Online endpoints write that side-channel for you — here, those ~8 highlighted lines are the entire "missing feature."

---

## Step 2 — Registering the three data assets

### What this step is doing, and why

An Azure ML **data asset** is just a *named, versioned pointer* to data sitting in a datastore. It is not a copy of the data — it's a label like "the production capture folder, version 1." The monitors in Steps 5 and 6 refer to data by these names, which means you can re-point or re-version the underlying data without editing every monitor.

There are exactly three, matching the Part 4 table:

| Asset | Contents | Why it exists |
|---|---|---|
| `model_training_reference` | The training/validation snapshot | The "known good" baseline that drift is measured *against* |
| `batch_scoring_production` | The capture folder from Step 1 | What actually happened in production |
| `batch_ground_truth` | Confirmed outcomes, arriving late | The answer key, joined later on `transaction_id` |

Note the **types**. The reference is registered as an `MLTABLE` because it's already a clean, finished tabular dataset. The production and ground-truth assets are registered as `URI_FOLDER` because they are *folders that keep growing* — new Parquet files land in production every run, and new labels land in ground truth over time. The preprocessing component (Step 4) is what turns those growing folders into a clean MLTable on demand.

```python
# register_assets.py — create the three versioned data assets from Part 4
from azure.ai.ml.entities import Data
from azure.ai.ml.constants import AssetTypes
from common import ml_client

# 1) Reference baseline: the training/validation snapshot the model learned from.
#    MLTable, because it is already a finished, clean tabular dataset.
reference = Data(
    name="model_training_reference",
    version="1",
    type=AssetTypes.MLTABLE,
    path="azureml://datastores/workspaceblobstore/paths/monitoring/reference/",
    description="Training/validation baseline for fraud model — drift measured vs this.",
)

# 2) Production capture: the FOLDER the batch deployment writes captured Parquet to.
#    URI_FOLDER, because new files keep landing here every scoring run.
production = Data(
    name="batch_scoring_production",
    version="1",
    type=AssetTypes.URI_FOLDER,
    path="azureml://datastores/workspaceblobstore/paths/monitoring/production/",
    description="Captured batch inputs + predictions + metadata + transaction_id.",
)

# 3) Ground truth: actual fraud outcomes, joined later on transaction_id (Step 6).
#    URI_FOLDER, because labels keep arriving on a delay.
ground_truth = Data(
    name="batch_ground_truth",
    version="1",
    type=AssetTypes.URI_FOLDER,
    path="azureml://datastores/workspaceblobstore/paths/monitoring/ground_truth/",
    description="Confirmed fraud labels, arriving on a delay; answer key for accuracy.",
)

for asset in (reference, production, ground_truth):
    ml_client.data.create_or_update(asset)
    print(f"Registered {asset.name}:{asset.version}")
```

---

## Step 3 — Wiring the scoring script into a batch deployment

### What this step is doing, and why

The scoring script from Step 1 needs a *home* — an endpoint and a deployment that runs it. Two settings here matter specifically for monitoring:

- `MODEL_VERSION` is injected as an **environment variable** so that `init()` can read it and stamp it onto every captured row. The deployment knows the model version; the script does not — so we pass it in.
- The capture output is routed to **the same datastore path** that `batch_scoring_production` (Step 2) points at. That is the join between "where the job writes" and "where the monitor reads." If these two paths disagree, the monitor will silently see no data.

```python
# deploy_batch.py — minimal batch endpoint + deployment hosting score.py
from azure.ai.ml.entities import (
    BatchEndpoint, ModelBatchDeployment, ModelBatchDeploymentSettings,
    Model, Environment, CodeConfiguration,
)
from azure.ai.ml.constants import BatchDeploymentOutputAction
from common import ml_client

endpoint = BatchEndpoint(
    name="fraud-batch", description="Fraud scoring batch endpoint with data capture."
)
ml_client.batch_endpoints.begin_create_or_update(endpoint).result()

model = ml_client.models.get(name="fraud-classifier", label="latest")

deployment = ModelBatchDeployment(
    name="capture-blue",
    endpoint_name="fraud-batch",
    model=model,
    code_configuration=CodeConfiguration(code="./src", scoring_script="score.py"),
    environment=Environment(
        conda_file="./env/conda.yaml",
        image="mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04:latest",
    ),
    compute="cpu-cluster",
    settings=ModelBatchDeploymentSettings(
        mini_batch_size=10,
        output_action=BatchDeploymentOutputAction.APPEND_ROW,
        output_file_name="predictions.csv",
        environment_variables={
            # Stamped onto every captured row by init() in score.py.
            "MODEL_VERSION": model.version,
            # Route the capture side-channel to the production asset's path.
            "AZUREML_BI_OUTPUT_PATH":
                "azureml://datastores/workspaceblobstore/paths/monitoring/production/",
        },
    ),
)
ml_client.batch_deployments.begin_create_or_update(deployment).result()
```

> Note: `AZUREML_BI_OUTPUT_PATH` is used here as an explicit, self-documenting handle that `score.py` reads. In your environment, confirm the actual output-mount variable your runtime exposes (it varies by runtime version) or pass an explicit pipeline output — the principle (capture lands where `batch_scoring_production` reads) is what matters.

---

## Step 4 — The preprocessing component: raw capture → MLTable

### What this step is doing, and why

This is the linchpin (Part 6), and the part most teams don't realise they need. Here is the mismatch it resolves:

- **What Step 1 produced:** a folder full of many small Parquet files, one per mini-batch, accumulating across every run, with no notion of time windows. Messy but cheap to write.
- **What the monitor wants:** one clean, tabular **MLTable** containing *only the rows for the time window it's currently evaluating*.

The preprocessing component is the adapter between those two. When a monitor runs, Azure ML invokes this component and passes it three inputs: the **window start**, the **window end**, and the **folder of raw data**. The component's job is to (a) read all the Parquet files, (b) keep only rows whose `scored_at` falls inside `[start, end)`, and (c) emit the result as an MLTable. That's it.

Why is this mandatory for batch but not for online? Because the online data collector writes data *already* in the monitor's expected layout. Batch capture is raw, so *something* has to reshape it — and that something is this component. It is doing, by hand, exactly what the online collector does automatically. This is why Part 6 calls it "the data-collection step left as your homework, part two."

Two details worth calling out:

- **The three input names (`data_window_start`, `data_window_end`, `input_data`) are a contract.** The monitor passes these in by position/name; the component must accept them. Don't rename them casually.
- **The output type is `mltable`, not `uri_folder`.** The monitor will only accept an MLTable here, which is why the script ends by calling `from_parquet_files(...).save(...)` to write the MLTable metadata alongside the data.

### The component definition (YAML)

Monitors reference components by their registered spec, so the component is defined in YAML:

```yaml
# preprocessing/spec.yaml — custom preprocessing component for batch monitoring
$schema: https://azuremlschemas.azureedge.net/latest/commandComponent.schema.json
type: command
name: batch_monitor_preprocessor
display_name: Batch Output → Monitor MLTable
version: "1"
inputs:
  # These three names are the CONTRACT the Azure ML monitor passes in.
  data_window_start: { type: string }
  data_window_end:   { type: string }
  input_data:        { type: uri_folder }
outputs:
  preprocessed_data: { type: mltable }   # monitor only accepts MLTable here
code: ./src
environment: azureml://registries/azureml/environments/sklearn-1.5/labels/latest
command: >-
  python preprocess.py
  --data_window_start ${{inputs.data_window_start}}
  --data_window_end ${{inputs.data_window_end}}
  --input_data ${{inputs.input_data}}
  --preprocessed_data ${{outputs.preprocessed_data}}
```

### The logic it runs

```python
# preprocessing/src/preprocess.py — reshape captured Parquet into monitor MLTable
import argparse
from pathlib import Path

import pandas as pd
from mltable import from_parquet_files


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_window_start", required=True)   # passed by monitor
    p.add_argument("--data_window_end", required=True)     # passed by monitor
    p.add_argument("--input_data", required=True)          # captured folder
    p.add_argument("--preprocessed_data", required=True)   # MLTable output dir
    args = p.parse_args()

    start = pd.Timestamp(args.data_window_start)
    end = pd.Timestamp(args.data_window_end)

    # (a) Load EVERY captured Parquet file the deployment has written.
    files = list(Path(args.input_data).rglob("*.parquet"))
    df = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)

    # (b) Keep only rows scored inside the window the monitor asked for.
    #     This is why score.py stamped scored_at on every row.
    df["scored_at"] = pd.to_datetime(df["scored_at"])
    df = df[(df["scored_at"] >= start) & (df["scored_at"] < end)]

    # (c) Emit as MLTable — the tabular format every Azure ML signal consumes.
    out = Path(args.preprocessed_data)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "data.parquet", index=False)
    tbl = from_parquet_files([{"file": str(out / "data.parquet")}])
    tbl.save(str(out))


if __name__ == "__main__":
    main()
```

Register it so the monitors can reference it by name:

```python
# register_component.py
from azure.ai.ml import load_component
from common import ml_client

component = load_component(source="./preprocessing/spec.yaml")
ml_client.components.create_or_update(component)
```

---

## Step 5 — The scheduled drift + data quality monitor

### What "on a schedule" actually means, and why

A monitor is not a live stream — it is a **job that wakes up on a cadence** (a `RecurrenceTrigger`), grabs a window of recent production data, computes statistics, compares them to a baseline, and raises an alert if a threshold is crossed. Think of it as a recurring health check, not a continuous heartbeat.

When this monitor fires, here is the sequence Azure ML runs:

1. It determines the time window to evaluate (by default, since the last run).
2. It calls the **preprocessing component** (Step 4) twice — once to get the production MLTable for that window, once for the reference baseline.
3. It computes each **signal** over those tables.
4. If any metric breaches its threshold, it fires the alert.

This monitor carries two signals:

- **`DataDriftSignal`** compares the *distribution* of each input feature now versus the training baseline, and also covers prediction drift. It uses measures like **Jensen-Shannon distance** and **Population Stability Index (PSI)** to put a single number on "how different are these two distributions," then alerts if that number crosses a threshold (PSI ≳ 0.2 is a common "something meaningfully changed" line). The valuable part: this needs **no labels**, so it's your early warning while you wait for ground truth.
- **`DataQualitySignal`** is the unglamorous, highest-ROI check: null rates, type mismatches, out-of-range values. Most "the model went crazy" incidents are actually a broken upstream pipeline feeding garbage. This is the smoke detector.

Both run on **serverless Spark**, which is why a `SparkResourceConfiguration` is specified — the monitor spins up Spark compute on demand, runs the comparison, and tears it down. You don't manage a cluster.

Why **daily**? Drift and quality can be checked as often as data arrives, and a day is a sensible cadence for a batch job that runs daily. (Contrast with Step 6, which runs weekly because labels accrue slowly.)

```python
# monitor_drift_quality.py — scheduled data drift + data quality monitor
from azure.ai.ml.entities import (
    MonitorSchedule, MonitorDefinition, SparkResourceConfiguration,
    DataDriftSignal, DataQualitySignal,
    ProductionData, ReferenceData,
    MonitorFeatureFilter, MonitoringTarget, AlertNotification,
)
from azure.ai.ml.entities import RecurrenceTrigger
from common import ml_client

PREPROCESSOR = "azureml:batch_monitor_preprocessor:1"  # the component from Step 4

# Production data: the capture folder, reshaped each run by the preprocessor.
production = ProductionData(
    input_data=ml_client.data.get("batch_scoring_production", version="1"),
    data_context="model_inputs",
    pre_processing_component=PREPROCESSOR,
)
# Reference data: the training baseline drift is measured against.
reference = ReferenceData(
    input_data=ml_client.data.get("model_training_reference", version="1"),
    data_context="training",
    pre_processing_component=PREPROCESSOR,
)

# Data drift: covers input-feature drift AND prediction drift. No labels needed.
drift = DataDriftSignal(
    production_data=production,
    reference_data=reference,
    features=MonitorFeatureFilter(top_n_feature_importance=10),
    # Thresholds map to the "how different is too different" line.
    # (Metric/threshold field names are version-sensitive — verify in docs.)
)

# Data quality: nulls, type mismatches, out-of-range — the smoke detector.
quality = DataQualitySignal(
    production_data=production,
    reference_data=reference,
)

monitor_def = MonitorDefinition(
    compute=SparkResourceConfiguration(
        instance_type="standard_e4s_v3", runtime_version="3.4"
    ),
    monitoring_target=MonitoringTarget(
        ml_task="classification",
        endpoint_deployment_id="azureml:fraud-batch:capture-blue",
    ),
    monitoring_signals={"data_drift": drift, "data_quality": quality},
    alert_notification=AlertNotification(emails=["ml-oncall@contoso.com"]),
)

# The SCHEDULE: wake up once a day and run the monitor job.
schedule = MonitorSchedule(
    name="fraud-drift-quality",
    trigger=RecurrenceTrigger(frequency="day", interval=1),
    create_monitor=monitor_def,
)
ml_client.schedules.begin_create_or_update(schedule).result()
```

---

## Step 6 — The scheduled model performance monitor (gated on ground truth)

### What this step is doing, and why

This is the "real thing" — actual accuracy, precision, recall — and it's the only monitor that needs **ground truth**. The challenge is timing: you score a transaction *today*, but you only learn whether it was truly fraud ~14 days later. So you cannot measure accuracy on fresh predictions; their labels don't exist yet.

The fix is a **monitoring window offset**. Instead of looking at the most recent data, this monitor looks *back* to a window old enough that the labels have arrived. The `BaselineDataRange` below says: "evaluate a 7-day window (`lookback_window_size="P7D"`) that ended 14 days ago (`lookback_window_offset="P14D"`)." So if today is day 0, it evaluates predictions from days −21 to −14 — every one of which now has a confirmed label. Draw this on a timeline; the offset confuses people until they see it.

Then the **join**. The monitor reads the production predictions *and* the `batch_ground_truth` labels, and lines them up on `transaction_id` (declared in `data_column_names`). This is the entire payoff of stamping `transaction_id` in Step 1 — without it, there is no way to know which outcome belongs to which prediction, and accuracy is impossible to compute.

Why **weekly**? Labels accrue slowly, so re-checking accuracy every day would compute almost the same number repeatedly. Weekly matches the rate at which new ground truth meaningfully accumulates.

```python
# monitor_performance.py — model accuracy monitor with delayed-label join
from azure.ai.ml.entities import (
    MonitorSchedule, MonitorDefinition, SparkResourceConfiguration,
    ModelPerformanceSignal, ProductionData, ReferenceData,
    MonitoringTarget, AlertNotification, RecurrenceTrigger,
)
from azure.ai.ml.entities import (
    ModelPerformanceClassificationThresholds, BaselineDataRange,
)
from common import ml_client

PREPROCESSOR = "azureml:batch_monitor_preprocessor:1"

# The OFFSET: only evaluate predictions whose labels have had time to arrive.
# Score daily, fraud confirmed ~14 days out → evaluate the window 21–14 days
# ago, so every row in scope already has ground truth.
production = ProductionData(
    input_data=ml_client.data.get("batch_scoring_production", version="1"),
    data_context="model_inputs_outputs",
    pre_processing_component=PREPROCESSOR,
    data_window=BaselineDataRange(lookback_window_size="P7D",
                                  lookback_window_offset="P14D"),
)

# Ground truth joined on the correlation key — no transaction_id, no accuracy.
ground_truth = ReferenceData(
    input_data=ml_client.data.get("batch_ground_truth", version="1"),
    data_context="ground_truth",
    pre_processing_component=PREPROCESSOR,
    data_column_names={"correlation_id": "transaction_id",
                       "target_column": "is_fraud"},
)

performance = ModelPerformanceSignal(
    production_data=production,
    reference_data=ground_truth,
    metric_thresholds=ModelPerformanceClassificationThresholds(
        accuracy=0.90, precision=0.80, recall=0.75,
    ),
)

monitor_def = MonitorDefinition(
    compute=SparkResourceConfiguration(
        instance_type="standard_e4s_v3", runtime_version="3.4"
    ),
    monitoring_target=MonitoringTarget(
        ml_task="classification",
        endpoint_deployment_id="azureml:fraud-batch:capture-blue",
    ),
    monitoring_signals={"model_performance": performance},
    alert_notification=AlertNotification(emails=["ml-oncall@contoso.com"]),
)

# Run WEEKLY — labels accrue slowly, so daily accuracy checks add no value.
schedule = MonitorSchedule(
    name="fraud-model-performance",
    trigger=RecurrenceTrigger(frequency="week", interval=1),
    create_monitor=monitor_def,
)
ml_client.schedules.begin_create_or_update(schedule).result()
```

The point to emphasise live: the performance monitor and the drift monitor read the *same* captured production data, but only this one also reads `batch_ground_truth`, and it can *only* line the two up because every row carries `transaction_id`. That's Step 1 paying off.

---

## Step 7 — Alerting: turning a breached threshold into action

### What this step is doing, and why

`AlertNotification(emails=...)` in Steps 5 and 6 is the quick path — an email when a threshold breaks. For real operations (paging, Teams, auto-remediation) you want the breach to become an *event* that other systems can react to. Azure ML monitors emit events; **Event Grid** routes them; an **Azure Monitor action group** fans them out to email, webhooks, SMS, or automation.

The flow is: monitor breaches threshold → emits a `ModelMonitoringDriftDetected` event → Event Grid subscription catches it → forwards to a webhook (or action group) → your handler opens a ticket, pages on-call, or kicks off retraining.

```bash
# action_group.sh — Azure Monitor action group: email + webhook
az monitor action-group create \
  --name ml-monitoring-actions \
  --resource-group <RESOURCE_GROUP> \
  --short-name mlmon \
  --action email ml-oncall ml-oncall@contoso.com \
  --action webhook ops-webhook https://ops.contoso.com/hooks/ml-drift
```

```bash
# event_grid.sh — route AML monitoring events to the action group's webhook
WORKSPACE_ID=$(az ml workspace show \
  --name <AML_WORKSPACE> --resource-group <RESOURCE_GROUP> --query id -o tsv)

az eventgrid event-subscription create \
  --name ml-drift-alerts \
  --source-resource-id "$WORKSPACE_ID" \
  --endpoint-type webhook \
  --endpoint https://ops.contoso.com/hooks/ml-drift \
  --included-event-types Microsoft.MachineLearningServices.ModelMonitoringDriftDetected
```

A handler closes the loop — open an incident, trigger retraining, or roll back the deployment:

```python
# alert_handler.py — minimal webhook receiver for a monitor drift event
import json
from http.server import BaseHTTPRequestHandler, HTTPServer


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        event = json.loads(self.rfile.read(int(self.headers["Content-Length"])))

        # Event Grid validation handshake on subscription creation.
        if event and event[0].get("eventType", "").endswith("SubscriptionValidationEvent"):
            code = event[0]["data"]["validationCode"]
            self._respond({"validationResponse": code})
            return

        for e in event:
            data = e.get("data", {})
            signal = data.get("signalName")
            print(f"Drift on signal={signal} deployment={data.get('deploymentName')}")
            # → page on-call, open a ticket, or kick off a retraining pipeline.
        self._respond({"status": "ok"})

    def _respond(self, body):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())


if __name__ == "__main__":
    HTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
```

---

## The one thread through all of it

`transaction_id`. You stamp it in **Step 1**, carry it through the production asset in **Step 2**, preserve it through the preprocessing component in **Step 4**, and cash it in at the ground-truth join in **Step 6** — the only thing standing between you and real accuracy numbers. Capture that key, and every other piece of the pipeline falls into place.
