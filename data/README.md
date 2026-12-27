# MediConnect development data

`hospitals.csv` is a synthetic development and testing dataset. Its hospital
names are labels only; bed capacities, availability, staffing, equipment,
coordinates, and operational metrics are not real-world hospital inventory
claims.

`patients.csv` is also synthetic development/testing data.

Patient intake symptoms are maintained in `utils/symptoms.py` as a
patient-reported, 286-item catalogue with categories, canonical names, search
aliases, and conservative prototype metadata. These are symptom descriptions,
not disease diagnoses or clinical guidance. The optional “Other” note and
post-result follow-up fields are page-only context and are not used to alter
triage or allocation.

The `total_general_beds`, `total_icu_beds`, and `total_emergency_beds` fields
are approved synthetic category capacities for the current development dataset.
They are configured to sum to each row's `total_beds` value and must not be
treated as production or clinical data.

`total_ventilators` and `total_oxygen_units` are likewise approved synthetic
development/test capacities. They are not real equipment inventory claims.

Doctor/staffing counts, listed departments, coordinates, and operational
metrics (`hospital_load`, `avg_waiting_time_minutes`, and
`patient_queue_length`) are synthetic as well. The labels use names of real
hospital organizations for recognizability only; they do not imply that any
associated value is a real inventory or service measurement. The source
generator is `scripts/GData.py`, which uses unseeded random values and rewrites
the CSV files when run. Real-world data integration is planned separately.
The generator's random formulas do not preserve the reviewed values in the
checked-in CSV, so regeneration should be treated as a deliberate dataset
replacement rather than a reproducible refresh.

`demand_history.csv` is a separate 1,800-row synthetic development dataset
(180 simulated days for each of the 10 hospitals). It is generated with a
fixed seed by `scripts/generate_demand_data.py` and contains simulated daily
arrivals, category bed demand, total bed demand, and average severity. Patient
demand represents new arrivals. Bed demand represents simulated
required/occupied beds: a deterministic persistence factor carries part of
the previous day's occupancy forward, and a portion of today's arrivals adds
new bed load. The persistence and category mix are development assumptions,
not medically authoritative length-of-stay or utilization estimates. Bed
demand therefore need not equal patient demand, and the category values sum to
the total bed demand. Specifically, each hospital carries forward roughly
72%--82% of the prior simulated occupancy (with deterministic noise), then
adds roughly 60%--65% of that day's arrivals. ICU and emergency shares use
small synthetic hospital/severity adjustments; general beds are the residual.
The dataset is used only to train and demonstrate the hospital-level demand
models; it is not real utilization or a live demand feed.

## Real-hospital manifest

`real_hospitals_manifest_v2.csv` is a separate source-backed static manifest
for the approved 11 physical hospital branches. It is not a replacement for
`hospitals.csv` and must not be merged with the synthetic dataset by row order
or by the old numeric hospital IDs.

The manifest's `REAL-01` through `REAL-11` values are stable external branch
identifiers. Source URL, source type, verification date, and research notes are
preserved during isolated import. A `lower_bound` qualifier preserves the
meaning of published values such as `500+`, `450+`, and `400+`.

Category capacities missing from the manifest receive explicit
`SYNTHETIC_DEVELOPMENT` fallback values in a fresh real-data test database.
Those values are not hospital-reported facts. Ventilator and oxygen capacities
and all available-resource values are also synthetic development operational
state, not real-time hospital availability.

Derived load, queue length, and waiting time continue to be calculated by
MediConnect from the target database's resources and patient lifecycle data.

Use the importer only with an explicit target database:

```powershell
python scripts/import_real_hospitals.py --database data/mediconnect_real_test.db
```

Do not point it at `data/mediconnect.db` during the initial import phase. The
manifest contains known gaps, including one missing coordinate pair and several
unsourced category capacities; values are not inferred.

## Database modes

The application defaults to the isolated real-hospital demonstration database
`data/mediconnect_real_demo.db` when `MEDICONNECT_DB_PATH` is unset:

```powershell
python app/app.py
```

To explicitly run the original synthetic database, select it before starting
Flask:

```powershell
$env:MEDICONNECT_DB_PATH = (Resolve-Path "data/mediconnect.db").Path
python app/app.py
```

Create/prepare the demo target explicitly first with
`scripts/seed_real_hospital_demo.py`. Application startup does not import data,
copy patients, or create/populate a real database. `scripts/migrate_hospitals.py`
is synthetic-only and refuses a non-default target. Changing the variable
requires a process restart; use a fresh browser session when switching modes
because sessions are mode-specific. The root `run_demo.ps1` and
`run_synthetic.ps1` scripts provide the same selections while restoring the
caller's environment variable on exit.

The demo seeder requires an explicit `--target` and a password supplied with
`--hospital-password` or the `MEDICONNECT_DEMO_HOSPITAL_PASSWORD` environment
variable. Pass `--rebuild` only when intentionally replacing an existing target.
For example:

```powershell
python scripts/seed_real_hospital_demo.py --target data/mediconnect_real_demo.db --hospital-password "<local-demo-password>"
```

The real target's resource availability and equipment totals are deterministic
synthetic development values. Load, queue length, and waiting time remain
derived by MediConnect; no live availability feed is implied.
