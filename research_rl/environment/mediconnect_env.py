"""Gymnasium-compatible, research-only MediConnect allocation environment.

The environment adapts the frozen Research V2 data and transition contracts in
``utils.research_pipeline_v2``. It never imports the Flask application or
SQLAlchemy and never writes research inputs or operational databases.
"""

from __future__ import annotations

import copy
from pathlib import Path
import json
import random

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from utils.research_pipeline_v2 import (
    SCENARIOS,
    _initial_states,
    _load_los,
    generate_patient_stream,
    load_v2_inputs,
    transform_demand,
)
from research_rl.environment.action_mask import (
    ACTION_COUNT,
    NO_ALLOCATION_ACTION,
    build_action_mask,
    validate_action,
)
from research_rl.environment.rewards import DEFAULT_REWARD_PATH, calculate_reward, load_reward_config
from research_rl.environment.state import HOSPITAL_IDS, build_observation, observation_dimension
from research_rl.environment.transitions import occupied_beds, release_due


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_CONFIG = ROOT / "research_rl" / "configs" / "rl1_environment_v1.json"


class MediConnectAllocationEnv(gym.Env):
    """One-action-per-synthetic-arrival environment with strict masks."""

    metadata = {"render_modes": []}

    def __init__(self, config_path: str | Path = DEFAULT_ENV_CONFIG, reward_path: str | Path = DEFAULT_REWARD_PATH, *, scenario: str | None = None, episode_days: int | None = None, allowed_hospital_ids: tuple[str, ...] | list[str] | None = None):
        super().__init__()
        self.config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.reward_config = load_reward_config(reward_path)
        self.scenario = scenario or self.config.get("scenario", "normal")
        if self.scenario not in SCENARIOS:
            raise ValueError(f"Unknown Research V2 scenario: {self.scenario}")
        self.episode_days = int(episode_days or self.config.get("episode_days", 30))
        if self.episode_days <= 0:
            raise ValueError("episode_days must be positive")
        self.hospitals, self.profiles, self.demand = load_v2_inputs()
        self.hospitals = self.hospitals.set_index("real_hospital_id").loc[list(HOSPITAL_IDS)].reset_index()
        configured_ids = allowed_hospital_ids if allowed_hospital_ids is not None else self.config.get("allowed_hospital_ids")
        self.allowed_hospital_ids = tuple(configured_ids or HOSPITAL_IDS)
        unknown_ids = set(self.allowed_hospital_ids) - set(HOSPITAL_IDS)
        if unknown_ids:
            raise ValueError(f"Unknown allowed hospital IDs: {sorted(unknown_ids)}")
        self.los_predictions = _load_los(self.profiles)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(observation_dimension(),), dtype=np.float32)
        self.action_space = spaces.Discrete(ACTION_COUNT)
        self._reset_runtime()

    def _reset_runtime(self) -> None:
        self.states: list[dict] = []
        self.stream: list[dict] = []
        self.distances: dict[str, float] = {}
        self.pressure: dict[str, float] = {}
        self.current_index = 0
        self.current_day = 0
        self.current_patient: dict | None = None
        self.current_mask = np.zeros(ACTION_COUNT, dtype=np.bool_)
        self.previous_imbalance = 0.0
        self.episode_steps = 0
        self.allocated_count = 0
        self.unmet_count = 0
        self.invalid_action_count = 0
        self.released_count = 0
        self._last_seed = None

    def _demand_window(self, start_day: int) -> tuple[object, list]:
        transformed = transform_demand(self.demand, self.scenario)
        dates = sorted(transformed["date"].unique())
        if start_day < 0 or start_day >= len(dates):
            raise ValueError("start_day is outside the Research V2 demand history")
        selected_dates = dates[start_day:start_day + self.episode_days]
        if not selected_dates:
            raise ValueError("No dates available for the requested episode")
        return transformed[transformed["date"].isin(selected_dates)].copy(), selected_dates

    def _strict_prior_pressure(self, date_value) -> dict[str, float]:
        prior = self.demand[self.demand["date"] < date_value]
        if prior.empty:
            return {hid: 0.0 for hid in HOSPITAL_IDS}
        recent = prior.sort_values("date").groupby("real_hospital_id").tail(7)
        values = recent.groupby("real_hospital_id")["bed_demand"].mean().to_dict()
        return {
            hid: min(1.0, max(0.0, float(values.get(hid, 0.0)) / max(1.0, float(self._state_by_id(hid)["total_beds"]))))
            for hid in HOSPITAL_IDS
        }

    def _state_by_id(self, hospital_id: str) -> dict:
        return next(state for state in self.states if state["real_hospital_id"] == hospital_id)

    def _prepare_current_patient(self) -> None:
        if self.current_index >= len(self.stream):
            self.current_patient = None
            self.current_mask = np.zeros(ACTION_COUNT, dtype=np.bool_)
            return
        patient = self.stream[self.current_index]
        day = int(patient["arrival_day"])
        if day != self.current_day:
            self.current_day = day
        released = 0
        for state in self.states:
            released += release_due(state, self.current_day)
        self.released_count += released
        self.current_patient = patient
        self.pressure = self._strict_prior_pressure(patient["arrival_date"])
        self.distances = dict(patient["distances"])
        self.current_mask = build_action_mask(patient, self.states)
        excluded_indices = [index for index, hospital_id in enumerate(HOSPITAL_IDS) if hospital_id not in self.allowed_hospital_ids]
        self.current_mask[excluded_indices] = False
        if not bool(self.current_mask[:NO_ALLOCATION_ACTION].any()):
            self.current_mask[NO_ALLOCATION_ACTION] = True

    def _observation(self) -> np.ndarray:
        if self.current_patient is None:
            # A terminal observation is still in the declared space.
            return np.zeros(self.observation_space.shape, dtype=np.float32)
        patient = dict(self.current_patient)
        patient["_weekday"] = int(np.datetime64(patient["arrival_date"], "D").astype("datetime64[D]").astype(int) + 3) % 7
        return build_observation(patient, self.states, self.distances, self.current_day, self.pressure)

    def _load_state(self) -> float:
        loads = []
        for state in self.states:
            if state["real_hospital_id"] not in self.allowed_hospital_ids:
                continue
            loads.append(occupied_beds(state) / max(1, int(state["total_beds"])))
        return float(np.std(np.asarray(loads, dtype=np.float32))) if loads else 0.0

    def _check_invariants(self) -> None:
        for state in self.states:
            for available, total in (
                ("available_general_beds", "total_general_beds"),
                ("available_icu_beds", "total_icu_beds"),
                ("available_emergency_beds", "total_emergency_beds"),
                ("ventilators_available", "total_ventilators"),
                ("oxygen_units", "total_oxygen_units"),
            ):
                if not (0 <= int(state[available]) <= int(state[total])):
                    raise RuntimeError(f"Resource invariant failed for {state['real_hospital_id']}: {available}")

    def _component_values(self, selected_state: dict | None, unmet: bool, invalid: bool) -> dict[str, float]:
        patient = self.current_patient or {}
        waits = []
        if selected_state is not None:
            waits = [max(0, self.current_day - item["arrival_day"]) * 5.0 for item in selected_state.get("active", [])]
        wait = (sum(waits) / len(waits) if waits else 0.0) / float(self.reward_config["reference_scales"]["waiting_minutes"])
        distance = 0.0 if selected_state is None else min(1.0, float(self.distances[str(selected_state["real_hospital_id"])]) / float(self.reward_config["reference_scales"]["distance_km"]))
        next_imbalance = self._load_state()
        imbalance_change = max(0.0, next_imbalance - self.previous_imbalance)
        pressure = 0.0 if selected_state is None else min(1.0, self.pressure.get(str(selected_state["real_hospital_id"]), 0.0))
        utilization = 0.0 if selected_state is None else min(1.0, occupied_beds(selected_state) / max(1, int(selected_state["total_beds"])))
        return {
            "waiting_time": min(1.0, max(0.0, wait)),
            "travel_distance": min(1.0, max(0.0, distance)),
            "load_imbalance_change": min(1.0, imbalance_change),
            "bottleneck_pressure": pressure,
            "unmet_allocation": float(unmet),
            "utilization": utilization,
            "invalid_action": float(invalid),
        }

    def _info(self, *, reward_components: dict | None = None, selected_action: int | None = None, reason: str = "") -> dict:
        return {
            "environment_version": self.config.get("environment_version"),
            "dataset_version": self.config.get("dataset_version"),
            "scenario": self.scenario,
            "hospital_order": list(HOSPITAL_IDS),
            "action_mask": self.current_mask.copy(),
            "current_patient_index": int(self.current_index),
            "current_day": int(self.current_day),
            "allocated": bool(selected_action is not None and selected_action != NO_ALLOCATION_ACTION and reason == "allocated"),
            "selected_action": selected_action,
            "selected_hospital_id": None if selected_action is None or selected_action == NO_ALLOCATION_ACTION else HOSPITAL_IDS[int(selected_action)],
            "reason": reason,
            "reward_components": reward_components or {},
            "allocated_count": int(self.allocated_count),
            "unmet_count": int(self.unmet_count),
            "invalid_action_count": int(self.invalid_action_count),
            "released_count": int(self.released_count),
            "residual_los_is_internal": True,
            "predicted_discharge_summary_is_policy_available": True,
        }

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._reset_runtime()
        self._last_seed = int(seed if seed is not None else 0)
        options = options or {}
        scenario = options.get("scenario", self.scenario)
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown Research V2 scenario: {scenario}")
        self.scenario = scenario
        start_day = int(options.get("start_day", self.config.get("start_day", 0)))
        demand_window, _ = self._demand_window(start_day)
        self.states = _initial_states(self.hospitals, self.scenario)
        self.stream = generate_patient_stream(self.profiles, self.hospitals, demand_window, self._last_seed, self.los_predictions)
        if not self.stream:
            raise RuntimeError("Research V2 stream is empty for the selected window")
        self.current_day = 0
        self._prepare_current_patient()
        self.previous_imbalance = self._load_state()
        self._check_invariants()
        info = self._info(reason="reset")
        info["seed"] = self._last_seed
        info["observation_dimension"] = observation_dimension()
        info["action_count"] = ACTION_COUNT
        return self._observation(), info

    def step(self, action):
        if self.current_patient is None:
            raise RuntimeError("step() called after episode termination; call reset()")
        mask_before = self.current_mask.copy()
        valid, validation_reason = validate_action(action, mask_before)
        action_value = int(action) if isinstance(action, (int, np.integer)) else None
        selected_state = None
        unmet = False
        invalid = False
        reason = ""
        pre_waiting = 0.0
        if self.current_patient is not None:
            all_waits = []
            for state in self.states:
                all_waits.extend(max(0, self.current_day - int(item["arrival_day"])) * 5.0 for item in state.get("active", []))
            if all_waits:
                pre_waiting = min(1.0, max(0.0, (sum(all_waits) / len(all_waits)) / float(self.reward_config["reference_scales"]["waiting_minutes"])))
        if not valid:
            invalid = True
            self.invalid_action_count += 1
            self.unmet_count += 1
            unmet = True
            reason = validation_reason
        elif action_value == NO_ALLOCATION_ACTION:
            self.unmet_count += 1
            unmet = True
            reason = "no_eligible_hospital"
        else:
            selected_state = self._state_by_id(HOSPITAL_IDS[action_value])
            patient = self.current_patient
            if patient["required_care_level"] == "ICU":
                bed = "available_icu_beds"
            elif patient["required_care_level"] == "Emergency":
                bed = "available_emergency_beds"
            else:
                bed = "available_general_beds"
            selected_state[bed] -= 1
            if int(patient["requires_ventilator"]):
                selected_state["ventilators_available"] -= 1
            if int(patient["requires_oxygen"]):
                selected_state["oxygen_units"] -= 1
            selected_state["active"].append({
                "arrival_day": int(patient["arrival_day"]),
                "discharge_day": int(patient["arrival_day"]) + max(1, int(patient["predicted_los"])),
                "patient": patient,
            })
            self.allocated_count += 1
            reason = "allocated"
        components = self._component_values(selected_state, unmet, invalid)
        # Waiting cost is the pre-allocation estimate, matching the frozen V2
        # metric rather than a post-reservation queue value.
        components["waiting_time"] = pre_waiting
        reward, reward_components = calculate_reward(components, self.reward_config)
        self.previous_imbalance = self._load_state()
        self.current_index += 1
        self.episode_steps += 1
        terminated = self.current_index >= len(self.stream)
        truncated = bool(self.episode_steps >= int(self.config.get("max_episode_steps") or 0) > 0 and not terminated)
        if not terminated and not truncated:
            self._prepare_current_patient()
        else:
            self.current_patient = None
            self.current_mask = np.zeros(ACTION_COUNT, dtype=np.bool_)
        self._check_invariants()
        info = self._info(reward_components=reward_components, selected_action=action_value, reason=reason)
        info["mask_before_action"] = mask_before
        info["selected_distance_km"] = None if selected_state is None else float(self.distances[str(selected_state["real_hospital_id"])])
        info["estimated_wait_minutes"] = float(pre_waiting * self.reward_config["reference_scales"]["waiting_minutes"])
        info["terminated"] = terminated
        info["truncated"] = truncated
        return self._observation(), float(reward), terminated, truncated, info
