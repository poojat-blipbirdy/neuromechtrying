from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np

from .controllers import (
    CONTACT_TERRAIN_SENSORY_PROTOCOL,
    CONTACT_TERRAIN_PROTOCOL,
    CPG_TIMING_PROTOCOLS,
    LEGACY_CPG_TIMING,
    LEGACY_SENSORY_PROTOCOL,
    REFERENCE_CPG_TIMING,
    SENSORY_PROTOCOLS,
    VISION_CONTACT_PROTOCOL,
    CPG_RBFN,
    CTRNN,
    CoupledCTRNN,
)
from .experiment import (
    BIPED_ANKLE_BALANCE_PROTOCOL,
    BIPED_ANKLE_PITCH_REFLEX_KD,
    BIPED_ANKLE_PITCH_REFLEX_KP,
    BIPED_ANKLE_ROLL_REFLEX_KD,
    BIPED_ANKLE_ROLL_REFLEX_KP,
    BIPED_PITCH_REFLEX_KD,
    BIPED_PITCH_REFLEX_KP,
    BALANCE_PROTOCOLS,
    BIPED_BALANCE_PROTOCOL,
    NO_BALANCE_PROTOCOL,
    QUADRUPED_PITCH_REFLEX_KD,
    QUADRUPED_PITCH_REFLEX_KP,
    QUADRUPED_ROLL_REFLEX_KD,
    QUADRUPED_ROLL_REFLEX_KP,
    SPEED_WINDOW_DURATION_S,
    STRAIGHTNESS_LIMIT_PER_LEG_LENGTH,
    run_episode,
)
from .morphology import MorphologyAdapter
from .hexapod_controller import HexapodWalkingCPG, HexapodWalkingCTRNN, HexapodWalkingCTRNNCPG

CONTROLLER_TYPES = {
    "cpg-rbfn": CPG_RBFN,
    "ctrnn": CTRNN,
    "ctrnn-cpg": CoupledCTRNN,
}


def controller_parameterization(
    controller_name: str, initial_parameters: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if controller_name == "cpg-rbfn":
        if initial_parameters.shape == (40,):
            return (np.full(40, 0.004), np.full(40, -2.0), np.full(40, 2.0))
        return (
            np.full(60, 0.08),
            np.full(60, -2.0),
            np.full(60, 2.0),
        )
    if controller_name == "ctrnn":
        scale = np.concatenate(
            (np.full(36, 0.5), np.full(6, 0.18), np.array([0.2]))
        )
        lower = np.concatenate(
            (np.full(36, -8.0), np.full(6, -2.5), np.array([-3.0]))
        )
        upper = np.concatenate(
            (np.full(36, 8.0), np.full(6, 2.5), np.array([1.0]))
        )
    elif controller_name == "ctrnn-cpg":
        scale = np.concatenate(
            (
                np.full(36, 0.35),
                np.full(6, 0.16),
                np.array([0.2, 0.2, 0.25, 0.03]),
            )
        )
        lower = np.concatenate(
            (
                np.full(36, -8.0),
                np.full(6, -2.5),
                np.array([-3.0, -4.0, np.log(0.2), -0.5]),
            )
        )
        upper = np.concatenate(
            (
                np.full(36, 8.0),
                np.full(6, 2.5),
                np.array([1.0, 4.0, np.log(20.0), 0.5]),
            )
        )
    else:
        raise ValueError(f"unsupported controller: {controller_name}")
    if initial_parameters.shape != scale.shape:
        raise ValueError(
            f"{controller_name} parameter shape {initial_parameters.shape} "
            f"does not match expected {scale.shape}"
        )
    return scale, lower, upper


def locomotion_objective(
    metrics: dict[str, Any],
    *,
    target_speed_m_s: float = 0.2,
    speed_tolerance_m_s: float = 0.05,
    diagonal_constraints: bool = False,
    supported_walking: bool = False,
) -> float:
    if supported_walking:
        if not diagonal_constraints:
            raise ValueError("supported walking requires diagonal constraints")
        metrics = dict(metrics)
        for key in (
            "window_forward_speed_m_s", "mean_forward_speed_leg_lengths_s",
            "gait_coordination_fraction", "ground_touchdowns_per_foot",
            "ground_liftoffs_per_foot", "gait_constraint_satisfied",
            "progress_constraint_satisfied", "raised_terrain_foot_contact_satisfied",
            "maximum_swing_foot_clearance_m", "foot_clearance_constraint_satisfied",
        ):
            metrics[key] = metrics[f"supported_{key}"]
    if target_speed_m_s <= 0 or speed_tolerance_m_s <= 0:
        raise ValueError("speed target and tolerance must be positive")
    speeds = np.asarray(metrics["window_forward_speed_m_s"], dtype=float)
    if speeds.size == 0 or not np.all(np.isfinite(speeds)):
        raise ValueError("window forward speeds must be nonempty and finite")
    normalized_speed_errors = np.clip(
        (speeds - target_speed_m_s) / speed_tolerance_m_s,
        -5.0,
        5.0,
    )
    speed_tracking_score = -float(np.mean(normalized_speed_errors**2))
    lateral_deviation = float(metrics["lateral_deviation_rms_per_leg_length"])
    attitude = float(metrics["roll_rms_rad"]) + float(metrics["pitch_rms_rad"])
    effort = float(metrics["dimensionless_actuator_torque_rms"])
    saturation = float(metrics["actuator_force_saturation_fraction"])
    score = (
        speed_tracking_score
        - lateral_deviation
        - 20.0
        * max(0.0, lateral_deviation - STRAIGHTNESS_LIMIT_PER_LEG_LENGTH)
        - 0.5 * float(metrics["heading_error_rms_rad"])
        - 100.0 * float(metrics["fell"])
        - 100.0 * float(metrics["posture_failure_fraction"])
        - 5.0 * float(metrics["normalized_minimum_height_deficit"])
        - 0.25 * attitude
        - 0.025 * effort
        - 0.5 * saturation
    )
    if diagonal_constraints:
        step_count = np.asarray(metrics["ground_touchdowns_per_foot"], dtype=int)
        liftoff_count = np.asarray(metrics["ground_liftoffs_per_foot"], dtype=int)
        if step_count.size == 0 or step_count.shape != liftoff_count.shape:
            raise ValueError("gait metrics require matching per-foot event counts")
        clearances = np.asarray(metrics["maximum_swing_foot_clearance_m"], dtype=float)
        minimum_clearance = float(metrics["minimum_swing_foot_clearance_m"])
        if (
            clearances.shape != step_count.shape
            or not np.all(np.isfinite(clearances))
            or minimum_clearance <= 0
        ):
            raise ValueError("gait metrics require finite per-foot clearance and a positive threshold")
        clearance_fraction = float(np.mean(np.clip(clearances / minimum_clearance, 0.0, 1.0)))
        moving_feet = float(np.mean((step_count > 0) & (liftoff_count > 0)))
        score += (
            15.0 * float(metrics["gait_coordination_fraction"])
            + 6.0 * moving_feet
            + 10.0 * clearance_fraction
            - 40.0 * max(0.0, 0.4 - float(metrics["mean_forward_speed_leg_lengths_s"]))
            - 100.0 * (not metrics["gait_constraint_satisfied"])
            - 100.0 * (not metrics["progress_constraint_satisfied"])
            - 100.0 * (not metrics["raised_terrain_foot_contact_satisfied"])
            - 100.0 * (float(metrics["nonfoot_ground_contact_fraction"]) > 0.01)
            - 100.0 * (not metrics["foot_clearance_constraint_satisfied"])
        )
    if supported_walking:
        score -= 100.0 * float(metrics["nonfoot_ground_contact_fraction"])
    return score


def _evaluate(
    parameters: np.ndarray,
    controller: Any,
    model: mujoco.MjModel,
    morphology: MorphologyAdapter,
    *,
    duration: float,
    controller_dt: float,
    target_speed_m_s: float,
    training_scenarios: list[tuple[mujoco.MjModel, str, int]] | None = None,
    diagonal_constraints: bool = False,
    supported_walking: bool = False,
) -> tuple[float, dict[str, Any]]:
    controller.set_trainable_parameters(parameters)
    scenarios = (
        [(model, "flat", 0)]
        if training_scenarios is None
        else training_scenarios
    )
    scenario_metrics = []
    scenario_scores = []
    for scenario_model, terrain, terrain_seed in scenarios:
        metrics = run_episode(
            scenario_model,
            controller,
            duration=duration,
            controller_dt=controller_dt,
            terrain=terrain,
            morphology=morphology,
            measure_supported_gait=supported_walking,
        )
        metrics["terrain_seed"] = int(terrain_seed)
        scenario_metrics.append(metrics)
        scenario_scores.append(
            locomotion_objective(
                metrics,
                target_speed_m_s=target_speed_m_s,
                speed_tolerance_m_s=(
                    0.1 * morphology.characteristic_length_m
                    if diagonal_constraints else 0.05
                ),
                diagonal_constraints=diagonal_constraints,
                supported_walking=supported_walking,
            )
        )
    aggregated = _aggregate_metrics(scenario_metrics)
    return float(np.mean(scenario_scores)), aggregated


def _aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("at least one terrain scenario is required")
    result: dict[str, Any] = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        if key == "fell":
            result[key] = any(values)
        elif key == "straightness_constraint_satisfied":
            result[key] = all(values)
        elif all(isinstance(value, (int, float, np.number)) for value in values):
            result[key] = float(np.mean(values))
        elif all(isinstance(value, list) for value in values):
            try:
                result[key] = np.mean(np.asarray(values, dtype=float), axis=0).tolist()
            except ValueError:
                result[key] = values
        else:
            result[key] = values[0]
    result["fall_fraction_across_training_terrains"] = float(
        np.mean([row["fell"] for row in rows])
    )
    result["scenario_metrics"] = rows
    return result


def train_controller(
    controller_name: str,
    controller: Any,
    model: mujoco.MjModel,
    morphology: MorphologyAdapter,
    output: str | Path,
    *,
    iterations: int = 8,
    population: int = 8,
    duration: float = 2.0,
    controller_dt: float = 0.002,
    seed: int = 0,
    target_speed_m_s: float = 0.2,
    training_scenarios: list[tuple[mujoco.MjModel, str, int]] | None = None,
    diagonal_vision: bool = False,
    supported_walking: bool = False,
    reference_cpg_timing: bool = False,
    biped_balance: bool = False,
    resume: bool = False,
    on_iteration: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    if controller_name not in CONTROLLER_TYPES:
        raise ValueError(f"unsupported controller: {controller_name}")
    if iterations <= 0 or population < 2 or duration <= 0:
        raise ValueError("iterations, population, and duration must be positive")
    if target_speed_m_s <= 0:
        raise ValueError("target_speed_m_s must be positive")
    if supported_walking and not diagonal_vision:
        raise ValueError("supported walking requires diagonal vision")
    if not isinstance(controller, CONTROLLER_TYPES[controller_name]):
        raise TypeError(f"controller instance does not match {controller_name}")
    if isinstance(controller, (HexapodWalkingCTRNN, HexapodWalkingCTRNNCPG)):
        controller.sensory_protocol = CONTACT_TERRAIN_SENSORY_PROTOCOL
    elif not isinstance(controller, HexapodWalkingCPG):
        controller.sensory_protocol = (
            VISION_CONTACT_PROTOCOL if diagonal_vision else LEGACY_SENSORY_PROTOCOL
        )
    controller.balance_protocol = (
        BIPED_BALANCE_PROTOCOL if biped_balance and morphology.name == "biped"
        else NO_BALANCE_PROTOCOL
    )
    if isinstance(controller, CPG_RBFN) and not isinstance(controller, HexapodWalkingCPG):
        controller.timing_protocol = (
            REFERENCE_CPG_TIMING if reference_cpg_timing else LEGACY_CPG_TIMING
        )
    if diagonal_vision:
        target_speed_m_s = 0.4 * morphology.characteristic_length_m
    rng = np.random.default_rng(seed)
    center = controller.get_trainable_parameters()
    noise_scale, lower, upper = controller_parameterization(
        controller_name, center
    )
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path = output_path.with_suffix(".progress.json")
    configuration = {
        "format": "neuromechanics-training-progress-v1",
        "controller": controller_name,
        "morphology": morphology.name,
        "morphology_model": morphology.model_version,
        "iterations": iterations,
        "population": population,
        "duration": duration,
        "controller_dt": controller_dt,
        "physics_dt": model.opt.timestep,
        "seed": seed,
        "target_speed_m_s": target_speed_m_s,
        "objective_version": (
            "supported-walking-v3" if supported_walking else
            "diagonal-vision-v2" if diagonal_vision else "speed-track-discrete-v3"
        ),
        "reference_cpg_timing": (
            controller.timing_protocol == REFERENCE_CPG_TIMING
            if isinstance(controller, CPG_RBFN)
            else controller.gait.timing_protocol == REFERENCE_CPG_TIMING
            if isinstance(controller, HexapodWalkingCTRNNCPG)
            else reference_cpg_timing
        ),
        "initial_parameters_sha256": hashlib.sha256(center.tobytes()).hexdigest(),
        "scenarios": [
            {"terrain": terrain, "seed": scenario_seed, "physics_dt": scenario_model.opt.timestep}
            for scenario_model, terrain, scenario_seed in (
                training_scenarios if training_scenarios is not None else [(model, "flat", 0)]
            )
        ],
    }
    if hasattr(controller, "controller_version"):
        configuration["controller_version"] = controller.controller_version
    if controller.balance_protocol != NO_BALANCE_PROTOCOL:
        configuration["balance_protocol"] = controller.balance_protocol
    if resume and progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress["configuration"] != configuration:
            raise ValueError(f"training configuration does not match progress file: {progress_path}")
        center = np.asarray(progress["center"], dtype=float)
        best_parameters = np.asarray(progress["best_parameters"], dtype=float)
        if center.shape != noise_scale.shape or best_parameters.shape != noise_scale.shape:
            raise ValueError("progress parameter shape does not match controller")
        best_score = float(progress["best_score"])
        best_metrics = progress["best_metrics"]
        sigma = float(progress["sigma"])
        history = progress["history"]
        if not history or [row["iteration"] for row in history] != list(range(len(history))):
            raise ValueError("progress history is empty or nonconsecutive")
        if len(history) > iterations + 1:
            raise ValueError("progress history exceeds the requested iteration count")
        baseline_metrics = history[0]["best_metrics"]
        initial_score = float(history[0]["best_score"])
        rng.bit_generator.state = progress["rng_state"]
    else:
        center = np.clip(center, lower, upper)
        best_parameters = center.copy()
        best_score, baseline_metrics = _evaluate(
            best_parameters, controller, model, morphology,
            duration=duration, controller_dt=controller_dt,
            target_speed_m_s=target_speed_m_s,
            training_scenarios=training_scenarios,
            diagonal_constraints=diagonal_vision,
            supported_walking=supported_walking,
        )
        best_metrics = baseline_metrics
        initial_score = best_score
        sigma = 1.0
        history = [
            {
                "iteration": 0,
                "best_score": float(best_score),
                "mean_score": float(best_score),
                "best_distance_x_m": float(baseline_metrics["distance_x_m"]),
                "candidate_scores": [],
                "best_parameters": best_parameters.tolist(),
                "best_metrics": baseline_metrics,
            }
        ]

    def save_progress() -> None:
        snapshot = {
            "configuration": configuration,
            "center": center.tolist(),
            "best_parameters": best_parameters.tolist(),
            "best_score": float(best_score),
            "best_metrics": best_metrics,
            "sigma": sigma,
            "history": history,
            "rng_state": rng.bit_generator.state,
        }
        temporary_path = progress_path.with_suffix(".tmp")
        temporary_path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
        temporary_path.replace(progress_path)

    save_progress()
    for iteration in range(len(history), iterations + 1):
        candidates: list[np.ndarray] = []
        scores: list[float] = []
        candidate_metrics: list[dict[str, Any]] = []
        perturbations = rng.standard_normal((population, center.size))
        for perturbation in perturbations:
            for sign in (-1.0, 1.0):
                candidate = np.clip(
                    center + sign * sigma * noise_scale * perturbation,
                    lower,
                    upper,
                )
                score, metrics = _evaluate(
                    candidate, controller, model, morphology,
                    duration=duration, controller_dt=controller_dt,
                    target_speed_m_s=target_speed_m_s,
                    training_scenarios=training_scenarios,
                    diagonal_constraints=diagonal_vision,
                    supported_walking=supported_walking,
                )
                candidates.append(candidate)
                scores.append(score)
                candidate_metrics.append(metrics)
        order = np.argsort(scores)[::-1]
        elite_count = max(2, len(order) // 4)
        elite_indices = order[:elite_count]
        elite_mean = np.mean(
            np.stack([candidates[index] for index in elite_indices]), axis=0
        )
        center = np.clip(0.5 * center + 0.5 * elite_mean, lower, upper)
        sigma = max(0.25, sigma * 0.9)
        top_index = int(order[0])
        if scores[top_index] > best_score:
            best_score = float(scores[top_index])
            best_parameters = candidates[top_index].copy()
            best_metrics = candidate_metrics[top_index]
        history.append(
            {
                "iteration": iteration,
                "best_score": float(best_score),
                "mean_score": float(np.mean(scores)),
                "best_distance_x_m": float(best_metrics["distance_x_m"]),
                "sigma": float(sigma),
                "candidate_scores": [float(score) for score in scores],
                "best_parameters": best_parameters.tolist(),
                "best_metrics": best_metrics,
            }
        )
        save_progress()
        if on_iteration is not None:
            on_iteration(history[-1])

    controller.set_trainable_parameters(best_parameters)
    checkpoint = {
        "format": "neuromechanics-controller-v1",
        "controller": controller_name,
        "morphology": morphology.name,
        "morphology_model": morphology.model_version,
        "parameters": best_parameters.tolist(),
        "training": {
            "objective_version": (
                "supported-walking-v3" if supported_walking else
                "diagonal-vision-v2" if diagonal_vision else "speed-track-discrete-v3"
            ),
            "sensory_protocol": controller.sensory_protocol,
            "cpg_timing_protocol": (
                controller.timing_protocol if isinstance(controller, CPG_RBFN)
                else controller.gait.timing_protocol
                if isinstance(controller, HexapodWalkingCTRNNCPG) else None
            ),
            "biped_pitch_reflex": {
                "applied_to": "both hip-flexion targets for all biped controllers",
                "proportional_gain": BIPED_PITCH_REFLEX_KP,
                "derivative_gain": BIPED_PITCH_REFLEX_KD,
            },
            "ankle_balance_protocol": (
                BIPED_ANKLE_BALANCE_PROTOCOL
                if morphology.ankle_actuator_names else None
            ),
            "ankle_balance_reflex_gains": (
                {
                    "roll": [
                        BIPED_ANKLE_ROLL_REFLEX_KP,
                        BIPED_ANKLE_ROLL_REFLEX_KD,
                    ],
                    "pitch": [
                        BIPED_ANKLE_PITCH_REFLEX_KP,
                        BIPED_ANKLE_PITCH_REFLEX_KD,
                    ],
                }
                if morphology.ankle_actuator_names else None
            ),
            "ankle_actuator_model": (
                {
                    "kp_Nm_per_rad": morphology.ankle_actuator_kp,
                    "kv_Nm_s_per_rad": morphology.ankle_actuator_kv,
                    "force_limit_Nm": morphology.ankle_actuator_force_limit,
                }
                if morphology.ankle_actuator_names else None
            ),
            "quadruped_postural_reflex": {
                "enabled": getattr(controller, "apply_postural_reflex", True),
                "applied_to": "front/rear hip-flexion and left/right abduction targets",
                "pitch_gains": [
                    QUADRUPED_PITCH_REFLEX_KP,
                    QUADRUPED_PITCH_REFLEX_KD,
                ],
                "roll_gains": [
                    QUADRUPED_ROLL_REFLEX_KP,
                    QUADRUPED_ROLL_REFLEX_KD,
                ],
            },
            "optimizer": "antithetic elitist evolution strategy",
            "initial_policy_evaluations": len(
                training_scenarios if training_scenarios is not None else [None]
            ),
            "candidate_evaluations_per_iteration": 2 * population,
            "total_rollout_evaluations": len(
                training_scenarios if training_scenarios is not None else [None]
            )
            * (1 + 2 * population * iterations),
            "total_parameter_evaluations": 1 + 2 * population * iterations,
            "perturbation_distribution": "standard normal",
            "initial_sigma": 1.0,
            "sigma_decay": 0.9,
            "minimum_sigma": 0.25,
            "elite_fraction": 0.25,
            "center_update": "0.5 * center + 0.5 * elite_mean",
            "objective": (
                "negative mean squared 0.5s-window forward speed error "
                + (
                    "normalized by 0.1 * characteristic length per second"
                    if diagonal_vision else "normalized by 0.05 m/s"
                )
                + " - RMS lateral path deviation / characteristic length"
                " - 20*max(0, RMS lateral path deviation / characteristic length - 0.25)"
                " - 0.5*heading_error_rms - 100*fall"
                " - 100*posture_failure_fraction"
                " - 5*normalized_minimum_height_deficit"
                " - 0.25*(roll_rms+pitch_rms)"
                " - 0.025*dimensionless_torque_rms"
                " - 0.5*actuator_force_saturation_fraction"
            ) + (
                " + 15*gait_coordination + 6*fraction_feet_with_touchdown_and_liftoff"
                " + 10*mean_clipped_swing_clearance"
                " - 40*max(0,0.4-speed_leg_lengths_s)"
                " - 100*failed_gait - 100*failed_progress"
                " - 100*missing_raised_terrain_foot_contact"
                " - 100*excess_nonfoot_ground_contact"
                " - 100*insufficient_foot_clearance"
                if diagonal_vision else ""
            ) + (
                "; speed, gait events and raised-foot contact count only during "
                "supported upright samples; -100*nonfoot_contact_fraction"
                if supported_walking else ""
            ),
            "target_speed_m_s": target_speed_m_s,
            "speed_tolerance_m_s": (
                0.1 * morphology.characteristic_length_m if diagonal_vision else 0.05
            ),
            "minimum_forward_speed_leg_lengths_s": 0.4 if diagonal_vision else None,
            "speed_window_duration_s": SPEED_WINDOW_DURATION_S,
            "terrain_scenarios_per_candidate": len(
                training_scenarios if training_scenarios is not None else [None]
            ),
            "training_terrain_types": sorted(
                {scenario[1] for scenario in training_scenarios}
                if training_scenarios is not None
                else {"flat"}
            ),
            "training_terrain_scenarios": (
                [
                    {"terrain": terrain, "seed": int(terrain_seed)}
                    for _, terrain, terrain_seed in training_scenarios
                ]
                if training_scenarios is not None
                else [{"terrain": "flat", "seed": 0}]
            ),
            "training_terrain_seeds": (
                sorted({int(scenario[2]) for scenario in training_scenarios})
                if training_scenarios is not None
                else [0]
            ),
            "iterations": iterations,
            "population": population,
            "rollout_duration_s": duration,
            "controller_timestep_s": controller_dt,
            "seed": seed,
            "initial_score": float(initial_score),
            "trained_score": float(best_score),
            "baseline_metrics": baseline_metrics,
            "trained_metrics": best_metrics,
            "history": history,
        },
    }
    if hasattr(controller, "controller_version"):
        checkpoint["controller_version"] = controller.controller_version
    if controller.balance_protocol != NO_BALANCE_PROTOCOL:
        checkpoint["training"]["balance_protocol"] = controller.balance_protocol
    if controller_name == "cpg-rbfn":
        checkpoint["checked"] = "indirect"
        checkpoint["ParameterSet"] = best_parameters.tolist()
    output_path.write_text(json.dumps(checkpoint, indent=2) + "\n", encoding="utf-8")
    return checkpoint


def load_controller_checkpoint(
    controller_name: str,
    controller: Any,
    checkpoint_path: str | Path,
    *,
    morphology_name: str | None = None,
    morphology_model: str | None = None,
) -> None:
    path = Path(checkpoint_path)
    checkpoint = json.loads(path.read_text(encoding="utf-8"))
    if checkpoint.get("controller") != controller_name:
        raise ValueError(
            f"checkpoint controller {checkpoint.get('controller')} "
            f"does not match requested {controller_name}"
        )
    if (
        morphology_name is not None
        and checkpoint.get("morphology") != morphology_name
    ):
        raise ValueError(
            f"checkpoint morphology {checkpoint.get('morphology')} "
            f"does not match requested {morphology_name}"
        )
    if (
        morphology_model is not None
        and checkpoint.get("morphology_model") != morphology_model
    ):
        raise ValueError(
            f"checkpoint morphology model {checkpoint.get('morphology_model')} "
            f"does not match requested {morphology_model}"
        )
    controller_version = getattr(controller, "controller_version", None)
    if controller_version is not None and checkpoint.get("controller_version") != controller_version:
        raise ValueError(
            f"checkpoint controller version {checkpoint.get('controller_version')} "
            f"does not match requested {controller_version}"
        )
    parameters = np.asarray(checkpoint.get("parameters"), dtype=float)
    sensory_protocol = checkpoint.get("training", {}).get(
        "sensory_protocol", LEGACY_SENSORY_PROTOCOL
    )
    if sensory_protocol not in SENSORY_PROTOCOLS:
        raise ValueError(f"unsupported checkpoint sensory protocol: {sensory_protocol}")
    controller.sensory_protocol = sensory_protocol
    if isinstance(controller, HexapodWalkingCTRNN) and sensory_protocol != CONTACT_TERRAIN_SENSORY_PROTOCOL:
        raise ValueError(
            "walking CTRNN requires "
            f"{CONTACT_TERRAIN_SENSORY_PROTOCOL} feedback"
        )
    balance_protocol = checkpoint.get("training", {}).get("balance_protocol", NO_BALANCE_PROTOCOL)
    if balance_protocol not in BALANCE_PROTOCOLS:
        raise ValueError(f"unsupported checkpoint balance protocol: {balance_protocol}")
    if balance_protocol != NO_BALANCE_PROTOCOL and checkpoint.get("morphology") != "biped":
        raise ValueError("biped balance protocol requires a biped checkpoint")
    controller.balance_protocol = balance_protocol
    if isinstance(controller, CPG_RBFN):
        timing_protocol = checkpoint.get("training", {}).get(
            "cpg_timing_protocol", LEGACY_CPG_TIMING
        )
        if timing_protocol not in CPG_TIMING_PROTOCOLS:
            raise ValueError(f"unsupported checkpoint CPG timing protocol: {timing_protocol}")
        controller.timing_protocol = timing_protocol
    elif isinstance(controller, HexapodWalkingCTRNNCPG):
        timing_protocol = checkpoint.get("training", {}).get(
            "cpg_timing_protocol", REFERENCE_CPG_TIMING
        )
        if timing_protocol != REFERENCE_CPG_TIMING:
            raise ValueError(
                f"walking CTRNN-CPG requires {REFERENCE_CPG_TIMING} timing"
            )
        if sensory_protocol != CONTACT_TERRAIN_SENSORY_PROTOCOL:
            raise ValueError(
                "walking CTRNN-CPG requires "
                f"{CONTACT_TERRAIN_SENSORY_PROTOCOL} feedback"
            )
        controller.gait.timing_protocol = timing_protocol
    controller.set_trainable_parameters(parameters)
