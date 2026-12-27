# MediConnect

MediConnect is a Flask-based hospital patient-allocation application. It
combines a rule-based clinical intake with a length-of-stay model and a
resource-aware hospital allocator so a patient can be routed to an eligible
hospital with an explainable recommendation.

## Problem statement

Patients and frontline teams need a quick, consistent way to translate
symptoms into an appropriate care level and identify a hospital that has the
required department, bed category, and equipment available. MediConnect is a
college-project prototype for demonstrating that workflow; it is not a
clinical decision or production hospital-management system.

## Current workflow

1. A patient opens the intake form and submits age and selected symptoms.
2. Rule-based triage calculates emergency flag, severity, priority,
   department, care level, and ventilator/oxygen requirements.
3. `models/model.pkl` predicts an expected length of stay.
4. Eligible hospitals are evaluated with the existing load/wait/queue score.
5. SQLite reserves the required resources and creates one `ALLOCATED` patient
   record atomically.
6. The result page displays the recommendation and the pre-reservation
   explainability snapshot.
7. Hospital staff can view live derived state and move authorized patients
   through `ALLOCATED`, `ADMITTED`, `DISCHARGED`, and `CANCELLED` states. Bed
   and equipment resources are released on discharge/cancellation.

### Patient symptom catalogue

The patient intake uses a 286-item patient-reported symptom catalogue across
16 expandable categories. A case-insensitive search also matches approved
aliases such as “stomach ache” → “abdominal pain” and “breathlessness” →
“shortness of breath”; the backend stores only the canonical symptom names.
The “Other / Can't find my symptom” note is optional and is displayed only on
the immediate result page. It is deliberately excluded from triage, LOS
prediction, equipment requirements, and allocation. The catalogue contains
symptoms rather than disease diagnoses, and its deterministic triage metadata
is prototype decision-support logic, not clinical guidance. Optional post-result
details (pain severity, onset, and duration) are page-only context and never
rerun or change an allocation.

## Main technical components

- **Flask** (`app/app.py`) — routes, intake/triage, model inference, and
  hospital dashboard/lifecycle endpoints.
- **SQLAlchemy + SQLite** (`utils/database.py`) — hospitals, resources,
  departments, doctors, patients, migrations, atomic reservation, lifecycle
  transitions, and derived hospital state.
- **Allocation evaluator** (`utils/allocation.py`) — eligibility checks,
  unchanged scoring, stable dataframe-order tie behavior, and explanation
  metadata. `assign_hospital(patient, hospitals_df)` remains compatible and
  returns a hospital name.
- **Templates/CSS** (`app/templates/`, `app/static/styles.css`) — patient and
  hospital-facing presentation.
- **Hospital data** (`data/`) — `hospitals.csv` remains the synthetic
  development fallback; `real_hospitals_manifest_v2.csv` is the separate
  source-backed static manifest used by the isolated real-data importer.
- **Diagnostics/tests** (`scripts/`) — allocation, lifecycle,
  explainability, database, and patient checks.

## Project structure

```text
app/
  app.py
  templates/
  static/
utils/
  allocation.py
  allocation_workflow.py
  context_questions.py
  database.py
  demand_prediction.py
  department_catalog.py
  distance.py
  los_compatibility.py
  navigation.py
  patient_metadata.py
  research_pipeline.py
  research_pipeline_v2.py
  research_rl3.py
  research_simulation.py
  scheduling.py
  symptom_catalogue.py
  symptoms.py
  triage_rules.py
models/
  model.pkl
  demand_model.pkl
  bed_demand_model.pkl
  demand_metrics.json
  train_model.py
  train_demand_model.py
scripts/
  GData.py
  database/import/seed/migration scripts
  test_*.py and validation scripts
  research experiment/evaluation/finalization scripts
data/
  research_v2/
  research_results*/
  README.md
research_rl/
  agents/
  configs/
  environment/
  evaluation/
  training/
  results/ (gitignored artifacts)
requirements-rl.txt
requirements.txt
run_demo.ps1
run_synthetic.ps1
.gitignore
README.md
```

## Requirements and setup

The verified development environment is Python 3.13.15 with the package
versions recorded in `requirements.txt`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run commands from the repository root. The application resolves its own root
paths, while `models/train_model.py` expects to be run from this directory.

## Database initialization

For a fresh checkout (or an existing database that needs missing rows), run:

```powershell
python scripts/migrate_hospitals.py
```

The script calls the SQLAlchemy table/migration setup and inserts hospitals,
resources, departments, and doctors that are missing from the database. It
does not regenerate CSV data and skips hospital rows that already exist.
Existing patient records are preserved. Do not delete `data/mediconnect.db`.

### Real-hospital import (isolated target only)

The approved real branch manifest is imported separately and deterministically:

```powershell
python scripts/import_real_hospitals.py --database data/mediconnect_real_test.db
```

The importer uses `REAL-01` through `REAL-11` as stable external branch keys,
preserves source/provenance metadata, and never targets the current demo
database during initial verification. Missing real category capacities use
explicitly labelled synthetic development fallbacks so the existing allocator
can run; they are not real hospital claims. Available beds, available
equipment, and those fallback capacities remain development state. The
synthetic `data/hospitals.csv` file and current patient records are not
overwritten or copied.

The separate demo database can be prepared with the real-hospital demo seeder:

```powershell
python scripts/seed_real_hospital_demo.py --target data/mediconnect_real_demo.db --hospital-password "<local-demo-password>"
```

`--target` is required. Supply the password with `--hospital-password` or the
`MEDICONNECT_DEMO_HOSPITAL_PASSWORD` environment variable. Use `--rebuild` only
when intentionally replacing an existing target; the seeder makes a backup
before replacing it. `scripts/import_real_hospitals.py` requires an explicit
`--database` target and rejects a missing target or the synthetic live database.

### Selecting a database at application startup

With `MEDICONNECT_DB_PATH` unset, MediConnect uses the isolated real-hospital
demonstration database at `data/mediconnect_real_demo.db`. To explicitly use
the original synthetic database, select it before starting Flask:

```powershell
$env:MEDICONNECT_DB_PATH = (Resolve-Path "data/mediconnect.db").Path
python app/app.py
```

The demo target must be prepared by the approved seeder first. Flask startup
never imports real hospitals or copies synthetic patients/accounts. Database
selection happens when `utils.database` is imported, so restart the process
after changing the variable. Use `run_demo.ps1` and `run_synthetic.ps1` for
convenient mode-specific launches. Patient and hospital browser sessions use
mode-specific cookie names; start a fresh browser session when switching
modes.

To return to the real-demo default, unset the variable and restart Flask:

```powershell
Remove-Item Env:MEDICONNECT_DB_PATH -ErrorAction SilentlyContinue
python app/app.py  # selects the real-demo default
```

Real-mode operational resources are deterministic synthetic development state,
not live hospital availability.

## Run the Flask application

```powershell
python app/app.py
```

The development server is exposed at `http://127.0.0.1:5000/`. The current
entry point enables Flask debug mode and uses a development secret key; this
configuration is not suitable for deployment.

## Demo patient flow

1. Open `/register`, provide an email, password, and confirmation, and submit.
2. The server normalizes the email, stores only a Werkzeug password hash, and
   creates a signed session containing `patient_account_id`.
3. Continue to `/input`, enter an age, select symptoms, and submit.
4. `/predict` performs triage, LOS prediction, eligibility, atomic resource
   reservation, and creates a clinical `Patient` record linked to the account.
5. Review the recommendation and optional **Why this hospital?** section, or
   open `/patient/history` to view only this account's records.
6. `/patient/logout` clears the patient session.

`/login` verifies registered accounts. Patient authentication is suitable for
this development project only; it is not production-grade identity
management.

## Demo hospital flow

1. Open `/hospital/login` and select one of the listed hospitals.
2. Use the shared development/demo password: `hospital123`.
3. The hospital-scoped dashboard shows category bed and equipment
   availability, derived load/wait/queue, departments, and assigned patients.
4. Resource availability can be updated within configured capacity limits.
5. Authorized lifecycle actions are available for that hospital's patients:
   admit an allocated patient, discharge an admitted patient, or cancel an
   allocated patient.

The shared password, hard-coded secret, and lack of CSRF/rate limiting are
intentional current-project limitations and must not be reused in production.

## Tests and diagnostics

Run these from the repository root:

```powershell
python -m py_compile app/app.py utils/database.py utils/allocation.py scripts/check_database.py scripts/check_patients.py scripts/GData.py scripts/migrate_hospitals.py scripts/pipeline.py scripts/test_allocation.py scripts/test_explainability.py scripts/test_lifecycle.py models/train_model.py
python scripts/test_allocation.py
python scripts/test_lifecycle.py
python scripts/test_explainability.py
python scripts/test_real_hospital_import.py
python scripts/check_database.py
python scripts/check_patients.py
```

The lifecycle test uses an isolated temporary SQLite database. The diagnostic
scripts inspect the configured `data/mediconnect.db`; take a backup before
running any command that intentionally initializes or migrates a real copy.

## Synthetic-data disclaimer

`data/hospitals.csv` and `data/patients.csv` are synthetic development/testing
datasets generated by `scripts/GData.py`. Hospital names are labels only. The
coordinates, bed capacities and availability, equipment capacities and
availability, staffing/doctor counts, departments, and operational metrics
(load, waiting time, and queue) are synthetic values and do not represent real
hospital inventory or service levels. `GData.py` uses Python's unseeded random
generator and rewrites the CSV files, so do not run it unless intentionally
regenerating the development dataset.

Separately, `data/real_hospitals_manifest_v2.csv` contains the approved
source-backed static manifest for `REAL-01` through `REAL-11`. The importer and
demo seeder use that separate reference layer; real-demo operational capacities
and availability include labelled synthetic development state. The demo does
not provide live real-world hospital availability. The manifest does not
overwrite the synthetic CSV datasets or copy their patient records.

## ML model

`models/model.pkl` is a serialized scikit-learn `RandomForestRegressor` with
100 trees and `random_state=42`. It predicts `expected_los_days` (predicted
length of stay in days). The Flask application loads it at startup, aligns
one-row intake features to the saved `feature_names_in_`, and uses the result
for LOS display and patient storage only; hospital selection still uses the
existing rule-based eligibility and load/wait/queue score.

The artifact was created with scikit-learn 1.6.0, while `requirements.txt`
specifies 1.9.0. The serialized model and runtime versions should be kept
compatible and model changes should be revalidated.

## Currently implemented vs planned

### Currently implemented

- Rule-based symptom triage and care-level requirements.
- LOS prediction from the checked-in model artifact.
- Department/bed/equipment eligibility and the existing allocation score.
- Atomic resource reservation and patient creation.
- Patient registration/login with hashed passwords, session identity, and
  ownership-filtered history.
- Derived hospital load, allocated-patient queue, and waiting time.
- Hospital-scoped dashboard and lifecycle transitions with resource release.
- Allocation explainability on the result page.
- Distance-assisted allocation using straight-line distance only within an
  operational score tolerance; distance does not replace the operational score.
- `/hospital-map` and external Google Maps direction links. The links open
  Google Maps and do not calculate road distance or travel time.
- Hospital demand analytics with synthetic forecasts and advisory suggestions;
  suggestions do not change resources or allocations.
- Priority-based scheduling recommendations for allocated patients; these do
  not automatically admit patients or change their status.
- Synthetic development data and diagnostics listed above.

### Planned / future

- Production-grade patient identity management and account recovery.
- ML cleanup, version pinning/revalidation, and model retraining decisions.
- Integration of real-world live availability feeds.
- Production security, deployment hardening, and final presentation polish.

## Research & RL Pipeline

`research_rl/` contains the isolated reinforcement-learning environment,
Double-DQN agents, training/evaluation code, and experiment configurations.
Install its dependencies in a separate `.venv-rl` environment:

```powershell
python -m venv .venv-rl
.\.venv-rl\Scripts\Activate.ps1
python -m pip install -r requirements-rl.txt
```

`requirements-rl.txt` includes the base requirements, PyTorch and Gymnasium. It
also supplies SciPy, used by `utils/research_pipeline*.py` and
`scripts/run_unified_experiment_v1.py` for research statistics.

Model checkpoints under `research_rl/models/*/*.pt` and artifacts under
`research_rl/results/*/*` are gitignored. Finalized result summaries are checked
in under `data/research_results_unified_v1*/`.

## Random Forest models and hospital analytics (Sprint 4.0)

MediConnect contains three Random Forest models: one patient-level LOS model
and two hospital-level demand models. `data/demand_history.csv` has 1,800
deterministic synthetic observations (180 days for 10 hospitals), generated by
`scripts/generate_demand_data.py`. It is simulated development data, not real
hospital utilization.

- Patient-level LOS: `models/model.pkl` predicts expected stay in days.
- Patient demand: `models/demand_model.pkl` predicts next-period simulated
  patient arrivals.
- Bed demand: `models/bed_demand_model.pkl` predicts next-period simulated
  required/occupied beds. A synthetic persistence process carries some prior
  occupancy forward, so bed demand is not equal to that day's arrivals.

`models/train_demand_model.py` uses lag/rolling-history features, one-hot
hospital identity, deterministic Random Forest models, and a chronological
80/20 date split. Held-out MAE, RMSE, and R² are stored in
`models/demand_metrics.json`. `utils/demand_prediction.py` produces a
non-negative seven-day simulated forecast.

The authenticated `/analytics` page is scoped to the logged-in hospital. It
compares historical and predicted arrivals and required/occupied beds with
configured capacity and availability, and shows category trends, charts, and
advisory planning suggestions. Suggestions do not alter resources or
allocations. There is no live demand feed or clinical validation.

## Patient scheduling (Sprint 4.1)

The hospital dashboard recommends an admission order for allocated patients:
priority (`Critical`, `High`, `Medium`, `Low`), longest established wait,
allocation timestamp, then patient ID. Records without `allocated_at` remain
visible and sort after timestamped patients of the same priority. Scheduling is
a deterministic decision-support rule; it does not automatically admit
patients or change patient data.
