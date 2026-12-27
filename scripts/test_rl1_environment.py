"""Database-independent RL-1 environment tests."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research_rl.environment.action_mask import NO_ALLOCATION_ACTION, build_action_mask, hospital_is_eligible
from research_rl.environment.mediconnect_env import MediConnectAllocationEnv
from research_rl.environment.state import HOSPITAL_IDS, observation_dimension
from research_rl.environment.transitions import release_due


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    protected = {
        path: digest(ROOT / path)
        for path in (
            "data/research_v2/hospital_reference.csv",
            "data/research_v2/simulation_hospital_config.csv",
            "data/research_v2/patient_profiles.csv",
            "data/research_v2/demand_history.csv",
        )
    }
    env = MediConnectAllocationEnv(episode_days=1)
    assert env.observation_space.shape == (observation_dimension(),)
    assert env.action_space.n == 12
    first_observation, first_info = env.reset(seed=1101)
    assert env.observation_space.contains(first_observation)
    assert first_info["hospital_order"] == list(HOSPITAL_IDS)
    assert first_info["action_mask"].shape == (12,)
    assert first_info["action_mask"].any()

    env2 = MediConnectAllocationEnv(episode_days=1)
    observation2, info2 = env2.reset(seed=1101)
    np.testing.assert_array_equal(first_observation, observation2)
    np.testing.assert_array_equal(first_info["action_mask"], info2["action_mask"])

    action = int(np.flatnonzero(first_info["action_mask"])[0])
    next_observation, reward, terminated, truncated, step_info = env.step(action)
    assert env.observation_space.contains(next_observation)
    assert np.isfinite(reward)
    assert isinstance(terminated, bool) and isinstance(truncated, bool)
    assert "symptoms" not in step_info and "instance_id" not in step_info
    assert step_info["residual_los_is_internal"] is True

    # Exact mask equivalence for the current patient and private states.
    expected_mask = build_action_mask(env2.current_patient, env2.states)
    np.testing.assert_array_equal(expected_mask, env2.current_mask)
    for index, state in enumerate(env2.states):
        assert expected_mask[index] == hospital_is_eligible(env2.current_patient, state)

    invalid_candidates = np.flatnonzero(~expected_mask[:NO_ALLOCATION_ACTION])
    if len(invalid_candidates):
        invalid_state = env2._state_by_id(HOSPITAL_IDS[int(invalid_candidates[0])])
        invalid_before = (invalid_state["available_general_beds"], invalid_state["available_icu_beds"], invalid_state["available_emergency_beds"])
        _, _, _, _, invalid_info = env2.step(int(invalid_candidates[0]))
        assert invalid_info["reason"] == "masked_action"
        assert invalid_before == (invalid_state["available_general_beds"], invalid_state["available_icu_beds"], invalid_state["available_emergency_beds"])

    # Reservation consumes only the selected care bed and required equipment.
    before = env2._state_by_id(HOSPITAL_IDS[action]).copy()
    env2.reset(seed=1101)
    action2 = int(np.flatnonzero(env2.current_mask)[0])
    selected_id = HOSPITAL_IDS[action2]
    selected = env2._state_by_id(selected_id)
    bed_key = {"ICU": "available_icu_beds", "Emergency": "available_emergency_beds"}.get(env2.current_patient["required_care_level"], "available_general_beds")
    available_before = selected[bed_key]
    vent_before = selected["ventilators_available"]
    oxygen_before = selected["oxygen_units"]
    _, _, _, _, post_info = env2.step(action2)
    assert selected[bed_key] == available_before - 1
    assert selected["ventilators_available"] == vent_before - int(env2.stream[0]["requires_ventilator"])
    assert selected["oxygen_units"] == oxygen_before - int(env2.stream[0]["requires_oxygen"])
    assert post_info["reason"] == "allocated"

    # Release helper restores exactly the reserved resources and never exceeds totals.
    active = selected["active"][0]
    selected["active"][0]["discharge_day"] = env2.current_day
    released = release_due(selected, env2.current_day)
    assert released == 1
    assert selected[bed_key] == available_before
    assert selected["ventilators_available"] == vent_before
    assert selected["oxygen_units"] == oxygen_before

    # Explicit no-eligible behavior: all hospital beds are unavailable.
    env3 = MediConnectAllocationEnv(episode_days=1)
    _, info3 = env3.reset(seed=1102)
    for state in env3.states:
        state["available_general_beds"] = state["available_icu_beds"] = state["available_emergency_beds"] = 0
        state["ventilators_available"] = state["oxygen_units"] = 0
    env3._prepare_current_patient()
    assert env3.current_mask[:NO_ALLOCATION_ACTION].sum() == 0
    assert bool(env3.current_mask[NO_ALLOCATION_ACTION])
    _, _, _, _, no_alloc = env3.step(NO_ALLOCATION_ACTION)
    assert no_alloc["reason"] == "no_eligible_hospital"
    assert no_alloc["unmet_count"] == 1

    # Reset restores private state and does not carry reservations across episodes.
    env4 = MediConnectAllocationEnv(episode_days=1)
    _, info4 = env4.reset(seed=1103)
    initial = [(s["available_general_beds"], s["available_icu_beds"], s["available_emergency_beds"]) for s in env4.states]
    valid4 = int(np.flatnonzero(info4["action_mask"])[0])
    env4.step(valid4)
    env4.reset(seed=1103)
    restored = [(s["available_general_beds"], s["available_icu_beds"], s["available_emergency_beds"]) for s in env4.states]
    assert restored == initial

    for path, expected in protected.items():
        assert digest(ROOT / path) == expected
    print("RL-1 environment tests passed (no database imports or writes).")


if __name__ == "__main__":
    main()
