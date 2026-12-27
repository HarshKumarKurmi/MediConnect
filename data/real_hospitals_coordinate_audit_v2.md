# REAL Hospital Coordinate Audit V2

**Scope.** This is a follow-up to the preserved V1 audit. It revisits REAL-02, REAL-03, and REAL-06 using the official Apollo destination evidence and the specified AtoZBrowse/OpenStreetMap listing. V1 files remain unchanged. No manifest, database, application allocation logic, or research experiment input was modified.

## Final V2 coordinate status

| Status | IDs | Interpretation |
|---|---|---|
| CONFIRMED | REAL-01, REAL-04, REAL-05, REAL-07, REAL-08, REAL-09, REAL-10, REAL-11 | Identity/address and coordinate evidence are sufficiently close for a standalone reference map, while source type remains visible. |
| REVIEW_REQUIRED | REAL-02, REAL-06 | A candidate is defensible, but competing points or a building/entrance ambiguity remains. |
| UNRESOLVED | REAL-03 | The official map candidate is stronger than the alternate, but no direct Apollo-published numeric coordinate was established. |

The machine-readable evidence is [real_hospitals_coordinate_audit_v2.csv](real_hospitals_coordinate_audit_v2.csv). Distances are straight-line Haversine distances from the original manifest pair; REAL-03 has no manifest pair, so its distance is blank.

### Flagged entries

#### REAL-02 — Apollo Speciality Hospital, Jayanagar

The official Apollo page identifies a 150-bed Jayanagar hospital at 212 Dr Parvathamma Rajkumar Road and exposes a “Get Direction” link. The destination candidate supplied by that official page is 12.9365087, 77.5843701. The manifest pair is 12.9329463, 77.5838692, approximately 399.8 m away. This is not enough evidence to overwrite the manifest: the difference may reflect a place pin, entrance, or building point. It remains `REVIEW_REQUIRED`.

#### REAL-03 — Apollo Hospitals, Sheshadripuram

The official Apollo page confirms the intended Platform Road branch, its 200-bed total, 40 ICU beds, and 10 emergency beds, and exposes an embedded map/directions destination. The official candidate is approximately 12.9882998, 77.5724713. The V1 alternate directory candidate is 12.9899334, 77.5723336. The official map destination receives greater evidentiary weight, but neither pair is presented as an Apollo-published numeric coordinate. The record therefore remains `UNRESOLVED`; both candidates remain in provenance.

#### REAL-06 — Fortis Hospital, Cunningham Road

AtoZBrowse identifies “Fortis Hospital Cunningham Road” at 14 Cunningham Road, Vasanth Nagar and exposes OSM coordinates 12.9882, 77.5943. This exactly matches the manifest pair. The older Hospitals Near Me directory gives 12.997198, 77.593689, about 1 km away, but does not show a building-level map proof. The AtoZBrowse/OSM point is preferred provisionally because the listing explicitly binds it to the intended Fortis branch/address; it remains `REVIEW_REQUIRED` until the OSM building/entrance is inspected and the conflict is resolved. The points were not averaged.

## Map-layer decision

All 11 branches have a defensible candidate pair for a standalone map dataset. The map layer includes all 11 but preserves `CONFIRMED`, `REVIEW_REQUIRED`, and `UNRESOLVED` status. Pending locations are visibly marked and are not presented as verified coordinates. The map layer contains identity/address/location provenance only; it contains no beds, availability, staffing, queue, waiting time, equipment, or allocation state.

The new compact dataset is [real_hospitals_map_v2.csv](real_hospitals_map_v2.csv). It is deliberately separate from `real_hospitals_manifest_v2.csv` and from the SQLAlchemy operational database. Directions links are generated from the candidate coordinates only and are clearly labelled as external Google Maps directions.

## Application integration findings

The existing patient-location map in `app/templates/index.html` is a separate Leaflet/OpenStreetMap map for the patient's optional intake location. It must remain untouched. The new public route `/hospital-map` renders the isolated map CSV and uses a separate Leaflet instance. A “Hospital Map” link is added to the shared public navigation; the route does not require patient or hospital authentication.

Markers are fitted to the plotted branches. Each popup shows hospital name, branch, address, verification status, source link, and a Google Maps directions link. Pending markers use a different visual treatment and a warning label. The page includes a plain-language notice that this is a location reference map and does not show live hospital-resource availability.

The application still obtains allocation coordinates from SQLAlchemy `Hospital` rows through `get_hospitals_dataframe()`. This map route does not import REAL-* hospitals into SQLAlchemy and does not change allocation, distance scoring, triage, patient records, or navigation behavior for existing results.

## Files and safety

Added:

- `data/real_hospitals_coordinate_audit_v2.csv`
- `data/real_hospitals_coordinate_audit_v2.md`
- `data/real_hospitals_map_v2.csv`
- `app/templates/hospital_map.html`

Modified only for the additive route/navigation/presentation:

- `app/app.py`
- `app/templates/base.html`
- `app/static/styles.css`

The V1 audit files, original manifest, `data/hospitals.csv`, `data/patients.csv`, `data/mediconnect.db`, models, allocation code, and research V2 inputs/results remain unchanged.

## Remaining limitations

- REAL-02 still needs building/entrance reconciliation before its manifest coordinate is changed.
- REAL-03 is not verified as an official Apollo-published coordinate; keep it `UNRESOLVED` for distance experiments.
- REAL-06 still has a roughly 1 km secondary-source conflict; do not average the points.
- A map marker is not evidence of current capacity or availability.
- Browser-level visual testing depends on the available local browser; the automated checks below verify route HTML and marker contracts.
