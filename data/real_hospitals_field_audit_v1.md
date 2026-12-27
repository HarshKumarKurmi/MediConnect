# Real Hospital Static Field Audit V1

**Scope and date.** Read-only evidence reconciliation for the 11 approved REAL-* Bengaluru branches, checked 2026-10-29. This audit creates a new versioned reference layer only. It does not modify `real_hospitals_manifest_v2.csv`, `real_hospitals_map_v2.csv`, V1 coordinate audits, the operational SQLite database, Flask code, research V2 inputs/results, or patient/resource records.

## Classification rules

- **VERIFIED_OFFICIAL** — value is explicitly stated on an official hospital/owner page or official filing.
- **VERIFIED_SECONDARY** — value is supported by a government, institutional, geographic, or other secondary source.
- **QUALIFIED_OR_LOWER_BOUND** — the source uses “+”, “over”, “close to”, or another non-exact qualifier; the numeric value is a conservative floor.
- **CONFLICTING_SOURCES** — more than one source gives materially different values or qualifiers; no conflict is silently discarded.
- **DERIVED_FROM_SOURCE** — explicitly derived from source wording (only REAL-03 General=150 from 200 total less the explicitly described 40 ICU and 10 emergency/patient-care remainder).
- **NOT_PUBLISHED** — no defensible published value was found for the field.
- **UNVERIFIED** — a candidate exists but is not sufficiently established (REAL-03 coordinates).

## Evidence summary

| Area | Supported values | Remaining limitations |
|---|---|---|
| Identity/name/branch/address | All 11 have official or institutional identity/address support. | A coordinate match is not treated as identity proof by itself. |
| Total beds | Official/owner pages support the primary values for Apollo, Fortis, Sakra and Manipal; Ramaiah/BGS/Mazumdar are lower bounds. | Aster retains a dated 502 conflict; Fortis Bannerghatta retains 400+; Fortis Cunningham retains 148; Manipal retains website 650. |
| General beds | None independently published. | REAL-03 General=150 is explicitly derived from Apollo wording only; it is not an independent report. |
| ICU beds | REAL-03=40, REAL-06=36, REAL-07=150, REAL-09=80 are official; REAL-11=144 is secondary/reference-only and intentionally blank in the proposed primary master. | Other branches remain unknown. |
| Emergency beds | REAL-03=10 is explicitly published. | No other branch has a defensible category bed count in the reviewed sources. |
| HDU beds | REAL-06=8 is explicitly published. | HDU is a separate field and is never converted to ICU/general/emergency. |
| Operation theatres | REAL-06=5, REAL-07=12, REAL-08=6 and REAL-09=12 are source-backed. | Fortis Bannerghatta has a conflicting 11-OT page tied to a 400+ claim; others remain unknown. |
| Specialities/departments | All 11 have official or source-backed service/specialty descriptions, preserved as descriptions rather than capability/availability claims. | Lists are not evidence of current staffing or resource availability. |
| Emergency service | Explicit round-the-clock/24x7 wording exists for REAL-01, 02, 04, 05, 06, 07, 08, 09, 10 and 11. REAL-03 has a published 10-bed emergency department but no explicit 24/7 statement in the reviewed page. | Emergency service hours do not imply emergency-bed capacity or live availability. |
| Coordinates | Proposed master uses the reviewed V2 map coordinates and preserves CONFIRMED/REVIEW_REQUIRED/UNRESOLVED statuses. | REAL-03 is unresolved; REAL-02 and REAL-06 remain review-required; alternate points stay in coordinate provenance. |

## Hospital-level decisions

- **REAL-01 / REAL-02:** keep official totals 350 and 150; no category/OT counts inferred.
- **REAL-03:** keep 200, ICU 40, emergency 10; General 150 is `DERIVED_FROM_SOURCE` only; no official numeric coordinate claim.
- **REAL-04:** primary total 500 as a conservative qualified value; retain 502 dated conflict.
- **REAL-05:** primary total 284; retain 400+ and the associated 11-OT statement as unresolved conflict/reference only.
- **REAL-06:** primary total 119, ICU 36, HDU 8, OTs 5; retain dated 148-bed conflict; HDU is not remapped.
- **REAL-07:** 500+ lower bound with 500 floor, ICU 150, OTs 12; 500 is not labelled exact.
- **REAL-08:** 450+ lower bound with 450 floor, OTs 6; no category capacities inferred.
- **REAL-09:** 350 beds, ICU 80, OTs 12, round-the-clock emergency; general/emergency category counts unknown.
- **REAL-10:** 400+ lower bound with 400 floor; categories/OT unknown.
- **REAL-11:** 600 licensed beds is the primary basis; website 650 is retained as a conflict; secondary ICU 144 is reference-only and not promoted.

## Dynamic data boundary

The proposed static master intentionally leaves current availability, occupancy, arrivals/demand, queues, waiting time, ventilators, oxygen, admissions/discharges, patient locations and LOS out of the real static layer. Static web pages are not a defensible source for live operational state. The operational importer’s synthetic fallback state remains isolated and explicitly labelled as development data.

## Files

- `real_hospitals_field_audit_v1.csv`: 154 field-level records (11 hospitals × 14 fields).
- `real_hospitals_static_master_proposed_v1.csv`: 11 proposed static records.
- No existing file was overwritten and no database/application/research result was changed.

## Recommended next decision

Approve the proposed master only as a reference/provenance layer. Keep capacity qualifiers and conflicts visible in downstream exports, and require a separate governance decision before any value is used to initialize simulation capacities or operational availability.

