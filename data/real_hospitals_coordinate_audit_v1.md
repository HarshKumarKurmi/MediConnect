# REAL Hospital Coordinate Audit V1

**Scope and date.** Read-only audit of `data/real_hospitals_manifest_v2.csv`, checked 2026-10-29. The original manifest, V1 data, operational SQLite database, application code, and research V2 inputs/results were not changed. Candidate coordinates are evidence for review, not an instruction to overwrite the manifest.

## Coordinate findings

The machine-readable audit is [real_hospitals_coordinate_audit_v1.csv](real_hospitals_coordinate_audit_v1.csv). It preserves the manifest pair, candidate pair, source URLs/types, cross-check URL, Haversine distance, status, confidence, evidence, and unresolved questions for all 11 IDs.

### Status summary

| Status | Hospitals |
|---|---|
| CONFIRMED (source identity and location agree closely) | REAL-01, REAL-04, REAL-05, REAL-07, REAL-08, REAL-09, REAL-10, REAL-11 |
| REVIEW_REQUIRED (coordinate-source disagreement) | REAL-02, REAL-06 |
| UNRESOLVED | REAL-03 |

### Per-branch conclusions

| ID | Candidate / manifest comparison | Evidence and remaining uncertainty |
|---|---|---|
| REAL-01 | Candidate 12.8961976, 77.5985971; 70.8 m from manifest | Official Apollo address and linked Google Maps place identify the Bannerghatta facility. Difference is consistent with a building/entrance pin. |
| REAL-02 | Candidate 12.9365087, 77.5843701; 399.8 m from manifest | Official Apollo pages confirm the Jayanagar branch, but the map candidate and manifest are materially separated. Resolve against the building footprint/place ID. |
| REAL-03 | Candidate 12.9882998, 77.5724713; manifest missing | Apollo identity/address is confirmed, but no sufficiently direct official numeric coordinate was established. A Vidal directory alternate is 12.9899334, 77.5723336. Preserve both as candidates until a primary point is approved. |
| REAL-04 | Candidate 13.0546111, 77.5897431; effectively identical | Government directory coordinate and official Aster address agree. |
| REAL-05 | Candidate 12.8948, 77.5986; identical | Fortis official address and secondary geographic coordinate agree. |
| REAL-06 | Candidate 12.9882166, 77.5943056; 1.9 m from manifest | Another directory reports 12.997198, 77.593689, about 1 km away. Keep REVIEW_REQUIRED; do not silently select either point. |
| REAL-07 | Candidate 13.02822, 77.56978; 48.7 m from manifest | OSM hospital feature and Government of Karnataka identity/address agree closely. |
| REAL-08 | Candidate 12.902375, 77.497693; 72.6 m from manifest | Official BGS geo-tagged institutional record supports the campus location. |
| REAL-09 | Candidate 12.93222, 77.68533; identical | OSM hospital feature and official Sakra address identify the same facility. |
| REAL-10 | Candidate 12.8066737, 77.6946919; 61.0 m from manifest | Geographic record and official Narayana facility identity agree; source warns its coordinate database is not guaranteed. |
| REAL-11 | Candidate 12.959703, 77.649219; 112.3 m from manifest | Secondary coordinate, official Manipal address, and government listing identify the same Old Airport Road hospital. |

Distances are straight-line Haversine distances, not road distance or navigation travel time. A small difference does not by itself indicate an error: hospital campus, building, entrance, and map-place pins can differ.

## Manifest accuracy and completeness audit

Classification vocabulary used below:

- **OFFICIAL** — directly stated by the named hospital or government/institutional source.
- **SECONDARY** — geographic directory, OSM-derived feature, or other non-primary location record.
- **DERIVED** — explicitly calculated from source facts; no such new coordinate is silently promoted here.
- **LOWER_BOUND** — published qualified figure such as “500+” represented conservatively by its floor.
- **SYNTHETIC** — development-only fallback; not a real hospital claim.
- **UNKNOWN** — not present or not sufficiently supported in the manifest.

| ID | Identity / address | Coordinates | Total beds / qualifier | Category capacities | OT | Departments / emergency | Provenance fields |
|---|---|---|---|---|---|---|---|
| REAL-01 | OFFICIAL | SECONDARY coordinate in manifest | OFFICIAL 350 / exact | UNKNOWN | UNKNOWN | Departments OFFICIAL; emergency wording is not frozen | source URL/type/date/notes present |
| REAL-02 | OFFICIAL | SECONDARY coordinate in manifest | OFFICIAL 150 / exact | UNKNOWN | UNKNOWN | Departments OFFICIAL; emergency field UNKNOWN | source URL/type/date/notes present |
| REAL-03 | OFFICIAL | UNKNOWN in manifest; candidate audit only | OFFICIAL 200 / exact | ICU 40 OFFICIAL; emergency 10 OFFICIAL; general 150 is DERIVED_FROM_SOURCE | UNKNOWN | Departments OFFICIAL; emergency 10 beds OFFICIAL | source URL/type/date/notes present; coordinate research gap in manifest |
| REAL-04 | OFFICIAL | SECONDARY coordinate in manifest | LOWER_BOUND 500 (“close to 500”) | UNKNOWN | UNKNOWN | Departments OFFICIAL; emergency UNKNOWN | source URL/type/date/notes present |
| REAL-05 | OFFICIAL | SECONDARY coordinate in manifest | OFFICIAL 284 / exact | UNKNOWN | UNKNOWN | Departments/emergency OFFICIAL | source URL/type/date/notes present |
| REAL-06 | OFFICIAL | SECONDARY coordinate in manifest | OFFICIAL 119 / exact | ICU 36 OFFICIAL; HDU 8 is separate and not remapped; General/Emergency UNKNOWN | OT 5 OFFICIAL | Departments/emergency OFFICIAL | source URL/type/date/notes present |
| REAL-07 | OFFICIAL | SECONDARY coordinate in manifest | LOWER_BOUND 500 (“500+”) | ICU 150 OFFICIAL; General/Emergency UNKNOWN | UNKNOWN | Departments/emergency OFFICIAL | source URL/type/date/notes present |
| REAL-08 | OFFICIAL | SECONDARY coordinate in manifest | LOWER_BOUND 450 (“over 450”) | UNKNOWN | OT 6 OFFICIAL | Departments OFFICIAL; emergency UNKNOWN | source URL/type/date/notes present |
| REAL-09 | OFFICIAL | SECONDARY coordinate in manifest | OFFICIAL 350 / exact | UNKNOWN | UNKNOWN | Departments/emergency OFFICIAL | source URL/type/date/notes present |
| REAL-10 | OFFICIAL | SECONDARY coordinate in manifest | LOWER_BOUND 400 (“400+”) | UNKNOWN | UNKNOWN | Departments/emergency OFFICIAL | source URL/type/date/notes present |
| REAL-11 | OFFICIAL identity/address; licensed capacity from corporate filing | SECONDARY coordinate in manifest | OFFICIAL licensed 600 / exact for licensed basis; website description may differ | UNKNOWN | UNKNOWN | Departments/emergency OFFICIAL | source URL/type/date/notes present |

No missing category capacity was inferred from total beds. The audit does not convert REAL-06 HDU into ICU, General, or Emergency capacity. Dynamic availability, occupancy, arrivals, demand, queue, waiting time, equipment, admissions/discharges, patient locations, and LOS are operational/simulation fields and are not established as real by this manifest.

## Current application data flow

The running application currently reads the operational SQLAlchemy database (`data/mediconnect.db` by default) through `utils.database.get_hospitals_dataframe()`. The dataframe supplies hospital names, latitude/longitude, beds, resources, departments, and derived state to `utils.allocation.evaluate_hospitals()`; it does not read `data/real_hospitals_manifest_v2.csv` at request time.

`data/hospitals.csv` is the legacy synthetic ten-hospital source used by `scripts/migrate_hospitals.py` for the synthetic database. Its numeric IDs and names are not the REAL-* identifiers and must not be matched by row order. `data/patients.csv` is a legacy/generated patient dataset; current patient records are stored in SQLite. The real manifest is an isolated reference input. `scripts/import_real_hospitals.py` explicitly requires a separate target database and refuses the live synthetic database, then initializes missing category/equipment/availability fields with clearly labelled synthetic development values.

Coordinate flow in the application is:

1. `Hospital.latitude`/`Hospital.longitude` are loaded into `get_hospitals_dataframe()`.
2. `utils/allocation.py` uses them for optional Haversine distance tie-breaking when patient coordinates are supplied.
3. `app/app.py` passes the selected hospital coordinates to `utils.navigation.build_directions_url()` for Google Maps directions.
4. `app/templates/index.html` uses Leaflet/OpenStreetMap only for the patient's optional intake location; the hospital result page presents the selected hospital distance/directions, not a database-wide hospital map.

The current map/distance code can consume real coordinates only after a deliberate isolated import/selection step. No allocation change is needed merely to add a static map layer, but REAL-* records must be imported into a target database or exposed through a separate read-only reference endpoint. Their unknown real capacities must not be used as current availability.

## Recommended data model and implementation sequence

1. Keep `hospital_reference` separate: REAL-* identity, branch, address, coordinates, published capacities and qualifiers, services, source URLs, verification dates, conflicts, and derivation notes.
2. Keep an operational-resource layer separate: current availability, queue, waiting time, staffing, oxygen, ventilators, occupancy, and admissions/discharges. Classify these as simulated unless supported by a current operational source.
3. Preserve explicit `UNKNOWN` values. A synthetic simulation may populate a parallel simulation configuration, but every fallback must carry `SYNTHETIC` provenance and must never overwrite a real unknown.
4. Resolve REAL-02, REAL-03, and REAL-06 coordinates before a production distance experiment. REAL-03 should retain both candidate points and must not be represented as an official Apollo-published coordinate without direct evidence.
5. For the map milestone, integrate only verified identity/address/coordinate records through a read-only reference layer. Keep the existing synthetic allocation database, patient records, allocation formula, and resource state unchanged until a separate import decision is approved.

## Commands and validation

Read-only inspection commands included file reads, `rg` searches, and a SQLite read-only query. The audit CSV was checked to contain exactly 11 unique REAL-* rows, all required columns, valid coordinate ranges for 10 candidate pairs plus one candidate with no manifest pair, and no writes to `data/mediconnect.db`. No generator, importer, migration, model training, experiment, or application code path was run against the live database.

## Remaining items

- REAL-02: reconcile the approximately 400 m official-map/manifest difference.
- REAL-03: approve a primary point and retain the alternate directory coordinate; neither is official Apollo-published, so this record remains UNRESOLVED.
- REAL-06: resolve the approximately 1 km coordinate-source conflict.
- Confirm whether production maps should show a campus centroid, hospital building, or public entrance.
- Obtain direct official place IDs/coordinates where high-precision directions are required.
