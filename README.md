# ModelSentinel

ModelSentinel is an AI model reliability intelligence MVP for registering and monitoring fraud classifiers. It includes a real scikit-learn training/inference path, persistent local storage, statistical drift calculations, model health scoring, an optional Snowflake repository and Cortex diagnosis provider, and a React dashboard backed by FastAPI.

The default demo is explicitly **simulated**: it generates seeded, imbalanced classification data and a shifted feature window. It does not download or claim to use the Kaggle dataset. A compatible labelled CSV can be uploaded to train a model. Current drift is an input/prediction signal; it does not establish performance loss. Performance degradation requires actual labels.

## Features

- Train a class balanced Random Forest on a labelled CSV or reproducible synthetic fraud example; evaluate accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix, and class balance.
- Generate model IDs, versions and joblib artifacts; accept prediction batches and retain input/output records.
- Compare numeric features with PSI, KS and Wasserstein distance; compare categorical frequencies with chi-square.
- Report runtime dependency health at `/api/system/dependencies`; scikit-learn and XGBoost are probed only on request, never imported during FastAPI startup.
- Create severity-labelled drift alerts and a factor-level heuristic health score. Missing performance labels are shown as unknown.
- Create evidence-grounded rule-based investigation reports, or opt into Snowflake Cortex `AI_COMPLETE`.
- Compare incumbent/candidate metrics with explicit human promotion approval.
- Local JSON persistence by default, or Snowflake `APP_STATE` persistence with artifacts on backend disk.
- React dashboard with model, monitoring, drift, investigation, comparison, alert and settings views, plus a persistent light/dark theme switch.

## Architecture and tree

```text
ModelSentinel/
├── backend/
│   ├── main.py, config.py, requirements.txt, Dockerfile
│   ├── database/{repositories.py,snowflake_connection.py,schema.sql}
│   ├── monitoring/{drift_detection.py,health_score.py,performance.py}
│   ├── services/diagnosis_service.py
│   ├── ml/                 # model training/inference is exposed through API service
│   ├── models/             # generated joblib artifacts (ignored)
│   ├── data/               # local JSON state (ignored)
│   └── tests/test_core.py
├── frontend/{src,package.json,vite.config.js,Dockerfile}
├── docs/ARCHITECTURE.md
├── docker-compose.yml
└── README.md
```

The browser talks only to FastAPI. Snowflake settings and Cortex prompts remain on the backend. Local mode is for a single development process; use Snowflake for shared state, and a durable artifact store and identity/tenant controls before production multi-organization use.

## Windows installation

Use Python 3.11+ and Node.js 20+.

```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --reload --app-dir ..
```

If running from repository root instead, activate the backend virtual environment and use `python -m uvicorn backend.main:app --reload`.

In another terminal:

```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

Open <http://localhost:5173>. API docs: <http://localhost:8000/docs>. The Vite dev server proxies `/api` to port 8000. Start the backend from the repository root for the documented import path.

## Snowflake setup

1. Copy `backend/.env.example` to `backend/.env`. `backend/config.py` loads that exact path regardless of the process working directory; process environment variables take precedence over file values.
2. Set `STORAGE_BACKEND=snowflake` and `SNOWFLAKE_ACCOUNT`, `SNOWFLAKE_USER`, `SNOWFLAKE_WAREHOUSE`, `SNOWFLAKE_DATABASE`, and `SNOWFLAKE_SCHEMA`.
3. For password auth, set `SNOWFLAKE_PASSWORD`. For SSO browser auth, set `SNOWFLAKE_AUTHENTICATOR=externalbrowser`; no password is needed.
4. Optional `SNOWFLAKE_ROLE` may be set. Execute `backend/database/schema.sql` with a Snowflake role that can create the database/schema/tables. The connection check verifies the active database/schema and all seven required tables, including `APP_STATE`.
5. Check connection status at `/api/snowflake/test` or in Settings. Settings reports connectivity separately from schema readiness and lists missing tables.
6. Set `CORTEX_ENABLED=true` and a supported `CORTEX_MODEL` to enable Cortex diagnosis. Cortex access depends on account region/privileges and is verified at runtime; the rule-based provider remains the fallback.

Never commit `.env`. Credentials are never returned by status endpoints or logged by this application. When valid Snowflake credentials are present, the repository selects Snowflake even if `STORAGE_BACKEND=local`; partial credentials or an explicitly selected but unconfigured Snowflake backend fail closed instead of silently using local JSON. With no Snowflake credentials and local mode selected, the service uses `backend/data/store.json`. Snowflake stores JSON operational records in `APP_STATE` and typed table projections; joblib model artifacts remain on backend disk.

With no `.env` and no Snowflake credentials, the default is `STORAGE_BACKEND=local` and `backend/data/store.json`. If Snowflake is selected or usable credentials are present, the repository fails closed on incomplete configuration instead of silently switching to local storage. Local JSON is process-locked for development but is not suitable for concurrent replicas.

## Windows Application Control and ML dependencies

The API does not load scikit-learn or XGBoost at startup. If the scikit-learn native runtime cannot load, the dashboard displays a warning and model training/inference endpoints return HTTP 503 with the loader detail. Stored models, historical monitoring, pure-Python drift/performance calculations, APIs and rule-based investigations remain available.

To restore real model training in a restricted Windows environment, ask the organization's Windows/Application Control administrator to approve a supported Python distribution and the signed, package-managed scikit-learn runtime for the project environment. Install the pinned requirements from an administrator-approved package source in that environment, then verify with:

```powershell
python -c "from sklearn.ensemble import RandomForestClassifier; print(RandomForestClassifier)"
python -m uvicorn backend.main:app --reload
Invoke-RestMethod http://127.0.0.1:8000/api/system/dependencies
```

Confirm `scikit_learn.available` and `ml_engine_available` are `true`. Follow the organization's approval process; do not weaken Application Control, copy blocked binaries into the environment, or run untrusted wheels. This project does not attempt to bypass those controls.

## Dataset and API

Kaggle's Credit Card Fraud dataset can be downloaded separately from <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>. It is not bundled. Upload a CSV containing a binary target column (default `Class`) to `POST /api/models/train`; numerical feature columns are used and missing numeric values are median-imputed. Identifiers/categorical encodings should be reviewed and prepared upstream. A stratified split is used.

Main endpoints:

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health`, `/api/snowflake/test` | Service and database status |
| GET | `/api/system/dependencies` | NumPy, Pandas, scikit-learn, XGBoost, Snowflake and application-mode status |
| GET/POST | `/api/models`, `/api/models/register` | List/register models |
| POST | `/api/models/train` | Train synthetic demo or multipart CSV |
| POST | `/api/predictions?model_id=…` | Infer and persist prediction batches |
| GET | `/api/monitoring/overview` | Overview metrics and recent events |
| POST/GET | `/api/drift/analyze?model_id=…`, `/api/drift/{model_id}` | Analyze current records or recent logs |
| POST | `/api/diagnosis/{model_id}` | Generate and persist investigation |
| GET | `/api/alerts`, `/api/investigations` | Audit history |
| POST | `/api/models/{model_id}/compare` | Compare with `{"candidate_id":"…"}` |
| POST | `/api/models/{model_id}/retrain` | Train/compare candidate from labelled CSV |
| POST | `/api/demo/run` | Seeded end-to-end simulated workflow |

Swagger provides full request schemas at `/docs`.

## Demonstration script

1. Start both services and open the dashboard. Settings should identify **Local mode** unless Snowflake is configured.
2. Click **Run demo workflow**. It trains a seeded imbalanced model, records holdout metrics and predictions, creates a shifted input window, analyzes drift, calculates a heuristic health snapshot and saves a diagnosis.
3. Inspect **Models** and note that the demo banner marks generated synthetic data.
4. Inspect **Drift intelligence**. Discuss feature shifts separately from actual performance loss; labels are absent from the simulated monitoring window.
5. Open **AI investigations** and inspect evidence, possible causes and recommendations. Cortex reports its provider when enabled; otherwise the provider is rule-based.
6. For a candidate comparison, upload labelled CSV in Model Management or submit `POST /api/models/{id}/retrain` with multipart `file` and `target`. Compare PR-AUC, recall and precision; no automatic promotion occurs.
7. Show **Alert center** and **Settings** for the audit trail and storage status.

## Tests and build

```powershell
python -m pytest backend/tests -q
cd frontend
npm.cmd run build
npm.cmd run lint
```

## Limitations and next steps

- The first model is a numeric-feature binary fraud classifier; categorical feature pipelines and configurable cost-based thresholds need dataset-specific design.
- Candidate models currently use Random Forest; XGBoost is not included in the runtime path.
- Prediction labels can be attached at inference or later. Current labelled performance is calculated in monitoring; the recall alert uses a visible 10 percentage point heuristic with a minimum sample size, not a formal significance test.
- The MVP has no authentication, RBAC, tenant isolation, rate limiting, encryption/key management, distributed job queue or deployment approval service.
- Local JSON persistence is for one process. Snowflake artifacts still need an external artifact store for multi-host deployment.
- Health factors and PSI cutoffs are explicit heuristics; tune against business impact before operational use.
- Snowflake Cortex syntax, model availability and privileges vary by account; verify with the target account and keep the fallback enabled.
