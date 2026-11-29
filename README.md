# PG Room Rent Predictor (Guwahati)

**SCSE3040 MLOps Mini Project** | Group **G064** | Problem **MP234** | Faculty: Dhananjay Kumar (Batch 14)

An end-to-end MLOps pipeline that predicts a fair monthly rent (`rent_rs`) for PG (paying guest) rooms in Guwahati, built for the **Guwahati Student Housing Board** (a made-up client). Students can spot an unfair rent before they sign, and honest owners fill rooms faster. This is a regression problem, scored with MAE (mean absolute error, in rupees per month).

## Team

| Name | Enrolment No. | GitHub |
|---|---|---|
| Raunak Jha | S24CSEU1136 | raunakjha13 |
| Devansh Rawat | S24CSEU1140 | - |
| Praveek Srivastava | S24CSEU1134 | Ken-Kaneki-09 |
| Devraj Rana Singh | S24CSEU0821 | DevrajRana01 |

Each member's work is visible in the commit history under their own GitHub account.

## Results at a glance

| Item | Result |
|---|---|
| Data problems found in `train.csv` | 4 of 7 present (leaking column, unit mix-up, sentinel value, spelling variants) |
| v1 model (trained on cleaned `train.csv`) | MAE 3,400.7 on the last 30% of `later.csv` |
| v2 model (train + first 70% of `later.csv`) | MAE 2,062.6 on the same rows, 39.3% lower |
| Promotion rule (v2 must be at least 15% better) | **Promote**, v2 is now `@champion` (version 2) |
| Most drifted feature | `building_age_yr` (PSI 3.46) |
| Worst-served locality | Sector East (v1 MAE 4,511.2) |
| Holdout predictions | 250 rows in `predictions/holdout_predictions.csv` |

## Data

| File | Rows | Period | Notes |
|---|---|---|---|
| `data/raw/train.csv` | 1000 | Jan-Jun 2026 | Typed by many people, messy. Tracked with DVC. |
| `data/raw/later.csv` | 300 | Jul-Aug 2026 | Arrived after v1 went live. Already clean. Tracked with DVC. |
| `data/raw/holdout_features.csv` | 250 | Sep 2026 | No target. Predicted at the end. |

The two large CSVs are tracked with DVC and are not stored in Git (see the `.dvc` files for their hashes). To re-run the data steps, place the three original CSVs in `data/raw/`. Never open and re-save them in Excel, because that changes the file hash.

### Data problems found and fixed

`src/rentpred/checks.py` tests for all seven problems. `src/rentpred/clean.py` fixes the four that are present.

| Problem | Found | Fix |
|---|---|---|
| Leaking column | `rent_in_signed_agreement` (correlation 0.999 with the target, missing from the holdout file) | Dropped |
| Unit mix-up | `room_area_sqft` in Sector East recorded in square metres (median 10.5x smaller) | Multiplied by 10.7639 |
| Sentinel value | `wifi_mbps` equals -1 in 54 rows | Treated as missing, filled with the median |
| Spelling variants | `furnishing` has 18 spellings of 3 levels | Normalised to `full`, `semi`, `unfurnished` |
| Duplicate rows | None | - |
| Stuck sensor | None (longest run is 2 rows) | - |
| Target typos | None | - |

`later.csv` and the holdout file are already clean and in square feet, so `clean_data` is applied to `train.csv` only. The leaking column is still dropped from `later.csv`.

## Model and tracking

A scikit-learn pipeline (one-hot encoding of `furnishing` and `locality`, then a random forest) is trained with three different settings. Every run is logged to MLflow (`mlflow.db`) with the `data_sha256` fingerprint of the original `train.csv` and an `mae_later` metric. The best run is registered as `mp234-rent-model` and given the `champion` alias. Settings and paths are read from `params.yaml`.

## Monitoring and retraining

After `later.csv` arrived, `src/rentpred/monitor.py` measured drift and fairness for v1.

| Column | PSI (train vs later) |
|---|---|
| `building_age_yr` | **3.4568** |
| `wifi_mbps` | 0.0618 |
| `distance_to_campus_km` | 0.0441 |
| `room_area_sqft` | 0.0387 |
| `sharing` | 0.0258 |
| `meals_per_day` | 0.0002 |

| Locality | v1 MAE on `later.csv` |
|---|---|
| Sector East | **4,511.2** |
| Sector West | 2,918.7 |
| Market Side | 2,889.8 |

`src/rentpred/retrain.py` retrains v2 and applies the client's rule: v2 replaces v1 only if its MAE on the last 30% of `later.csv` (sorted by date) is at least 15% lower. It was 39.3% lower, so v2 was promoted. `src/rentpred/predict.py` then predicted the holdout file with the champion.

## Prediction API

`POST /predict` accepts exactly these fields: `distance_to_campus_km`, `room_area_sqft`, `sharing`, `meals_per_day`, `building_age_yr`, `wifi_mbps`, `furnishing`, `locality`. It returns `{"prediction": <rupees>}`.

The client's two rules are enforced by the request schema, so bad input returns HTTP 422 before it reaches the model:

- `building_age_yr` above 70 is rejected.
- `room_area_sqft` below 40 is rejected.

`GET /health` returns `{"status": "ok"}`. Each prediction writes one JSON log line to the console.

## Deployment

| Item | Value |
|---|---|
| Docker image | `mp234-api:1.0` (`python:3.12-slim`) |
| Kubernetes Deployment | `mp234-api`, 3 replicas, container port 8000 |
| Kubernetes Service | `mp234-svc`, port 80 forwarding to 8000 |
| Probes | readiness and liveness on `/health` (liveness waits longer) |
| CI | GitHub Actions runs `pytest` on every push |

## How to run

Clone, create an environment and install the pinned libraries (Windows PowerShell):

```powershell
git clone https://github.com/raunakjha13/G064-MP234-guwahati-pg-rent-predictor.git
cd G064-MP234-guwahati-pg-rent-predictor
python -m venv mp234_env
.\mp234_env\Scripts\Activate.ps1
pip install -r requirements.txt
pytest
```

Start the API and open `http://127.0.0.1:8000/docs`:

```powershell
$env:PYTHONPATH="src"; uvicorn app.main:app --port 8000
```

Try a prediction:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body '{"distance_to_campus_km":2.5,"room_area_sqft":200,"sharing":2,"meals_per_day":2,"building_age_yr":10,"wifi_mbps":50,"furnishing":"semi","locality":"Sector West"}'
```

Build and deploy (Docker and a Kubernetes cluster are needed):

```powershell
docker build -t mp234-api:1.0 .
kubectl apply -f k8s/
```

Re-run the analysis (needs the three CSVs in `data/raw/`):

```powershell
$env:PYTHONPATH="src"
python src/rentpred/checks.py     # the seven data checks
python src/rentpred/monitor.py    # PSI and MAE per locality
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

`train.py`, `retrain.py` and `predict.py` write to `mlflow.db` and `models/model.joblib`. Running them again registers new model versions.

## Repository layout

```
src/rentpred/    checks, clean, train, retrain, predict, monitor, logging_config
app/main.py      FastAPI service
tests/           17 pytest tests, including TestClient tests for the API
k8s/             deployment.yaml, service.yaml
.github/         CI workflow
reports/         findings.yaml
models/          champion model
predictions/     holdout_predictions.csv
params.yaml      paths and model settings
mlflow.db        MLflow tracking and registry
```