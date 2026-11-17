from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .controllers import CPG_RBFN, CTRNN, CoupledCTRNN
from .experiment import (
    BIPED_ANKLE_BALANCE_PROTOCOL,
    BIPED_ANKLE_PITCH_REFLEX_KD,
    BIPED_ANKLE_PITCH_REFLEX_KP,
    BIPED_ANKLE_ROLL_REFLEX_KD,
    BIPED_ANKLE_ROLL_REFLEX_KP,
    BIPED_PITCH_REFLEX_KD,
    BIPED_PITCH_REFLEX_KP,
    QUADRUPED_PITCH_REFLEX_KD,
    QUADRUPED_PITCH_REFLEX_KP,
    QUADRUPED_ROLL_REFLEX_KD,
    QUADRUPED_ROLL_REFLEX_KP,
)
from .generate import make_generated_model
from .hexapod_controller import HexapodWalkingCPG, HexapodWalkingCTRNN, HexapodWalkingCTRNNCPG
from .quadruped_controller import QuadrupedWalkingCPG, QuadrupedWalkingCTRNN, QuadrupedWalkingCTRNNCPG
from .morphology import (
    BIPED_ANKLE_ACTUATOR_FORCE_LIMIT,
    BIPED_ANKLE_ACTUATOR_KP,
    BIPED_ANKLE_ACTUATOR_KV,
    biped_adapter,
    hexapod_adapter,
    make_biped_model,
    make_articulated_ankle_biped,
    make_flat_foot_standing_biped,
    make_quadruped_model,
    make_walking_quadruped,
    quadruped_adapter,
)
from .training import train_controller
from .world import make_hexapod_model


def _default_policy() -> Path:
    return (
        Path(__file__).resolve().parents[2]
        / "CPG-RBFN-framework"
        / "data"
        / "RL_job_base.json"
    )


def _build_morphology(
    name: str, terrain: str, seed: int, timestep: float,
    morphology_seed: int | None = None,
    experimental_flat_foot_biped: bool = False,
    experimental_ankle_biped: bool = False,
    experimental_quadruped_walking: bool = False,
):
    if experimental_flat_foot_biped and experimental_ankle_biped:
        raise ValueError("experimental biped model options are mutually exclusive")
    if (experimental_flat_foot_biped or experimental_ankle_biped) and morphology_seed is not None:
        raise ValueError("experimental biped models cannot be combined with a morphology seed")
    if experimental_quadruped_walking and morphology_seed is not None:
        raise ValueError("experimental quadruped walking cannot use a morphology seed")
    if morphology_seed is not None:
        return make_generated_model(
            name, morphology_seed, terrain=terrain, terrain_seed=seed, timestep=timestep,
        )
    if name == "hexapod":
        return (
            make_hexapod_model(terrain=terrain, seed=seed, timestep=timestep),
            hexapod_adapter(),
        )
    if name == "quadruped":
        if experimental_quadruped_walking:
            return make_walking_quadruped(terrain=terrain, seed=seed, timestep=timestep)
        return (
            make_quadruped_model(terrain=terrain, seed=seed, timestep=timestep),
            quadruped_adapter(),
        )
    if name == "biped":
        if experimental_ankle_biped:
            return make_articulated_ankle_biped(
                terrain=terrain, seed=seed, timestep=timestep,
            )
        if experimental_flat_foot_biped:
            return make_flat_foot_standing_biped(terrain=terrain, seed=seed, timestep=timestep)
        return (
            make_biped_model(terrain=terrain, seed=seed, timestep=timestep),
            biped_adapter(),
        )
    raise ValueError(f"unsupported morphology {name}")


def _build_controller(
    name: str, policy: Path | None, morphology: str,
    experimental_quadruped_walking: bool = False,
) -> Any:
    if name == "cpg-rbfn":
        if morphology == "quadruped" and experimental_quadruped_walking:
            if policy is not None:
                raise ValueError("quadruped walking uses its own CPG-RBFN initialization")
            return QuadrupedWalkingCPG()
        if morphology == "hexapod":
            if policy is not None:
                raise ValueError("hexapod walking uses its own CPG-RBFN initialization")
            return HexapodWalkingCPG()
        return CPG_RBFN(policy or _default_policy())
    if name == "ctrnn-cpg":
        if morphology == "hexapod":
            return HexapodWalkingCTRNNCPG()
        if morphology == "quadruped" and experimental_quadruped_walking:
            return QuadrupedWalkingCTRNNCPG()
        return CoupledCTRNN()
    if name == "ctrnn":
        return (
            HexapodWalkingCTRNN() if morphology == "hexapod"
            else QuadrupedWalkingCTRNN()
            if morphology == "quadruped" and experimental_quadruped_walking
            else CTRNN()
        )
    raise ValueError(f"unsupported controller {name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train morphology-matched locomotion policies on generated terrain."
    )
    parser.add_argument(
        "--morphology",
        choices=("all", "hexapod", "quadruped", "biped"),
        default="all",
    )
    parser.add_argument(
        "--controller",
        choices=("all", "cpg-rbfn", "ctrnn-cpg", "ctrnn"),
        default="all",
    )
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--experimental-quadruped-walking", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("neuromechanics/results/new1"),
    )
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--population", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="Resume matching per-iteration progress files.")
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--physics-dt", type=float, default=0.001)
    parser.add_argument("--controller-dt", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--morphology-seed", type=int,
        help="Train on a seeded symmetric morphology variant.",
    )
    parser.add_argument(
        "--experimental-flat-foot-biped", action="store_true",
        help="Use the experimental flat-foot biped; reliable walking is not established.",
    )
    parser.add_argument(
        "--experimental-ankle-biped", action="store_true",
        help="Use the separately versioned experimental biped with actuated ankles.",
    )
    parser.add_argument(
        "--training-terrain-seeds",
        type=int,
        nargs="+",
        default=(11, 23, 37),
    )
    parser.add_argument(
        "--training-terrains",
        choices=("randomized", "randomized_steps"),
        nargs="+",
        default=("randomized",),
    )
    parser.add_argument("--target-speed-m-s", type=float, default=0.2)
    parser.add_argument(
        "--diagonal-vision", action="store_true",
        help="Use diagonal gait/progress constraints; hexapod CPG-RBFN uses contact and terrain height instead of vision.",
    )
    parser.add_argument(
        "--supported-walking-objective", action="store_true",
        help="Count speed and steps only while upright and free of non-foot ground contact.",
    )
    parser.add_argument(
        "--biped-balance", action="store_true",
        help="Apply the experimental support-aware biped foot-lift gate.",
    )
    parser.add_argument(
        "--reference-cpg-timing", action="store_true",
        help="Update the CPG-RBFN at 60 Hz rather than every controller step.",
    )
    args = parser.parse_args()
    if args.experimental_flat_foot_biped and args.experimental_ankle_biped:
        parser.error("experimental biped model options are mutually exclusive")
    if (args.experimental_flat_foot_biped or args.experimental_ankle_biped) and args.morphology_seed is not None:
        parser.error("experimental biped models cannot be combined with --morphology-seed")
    if args.experimental_quadruped_walking and (
        args.morphology != "quadruped"
        or args.controller not in ("cpg-rbfn", "ctrnn-cpg", "ctrnn")
        or args.morphology_seed is not None or args.policy is not None
    ):
        parser.error("experimental quadruped walking requires quadruped/cpg-rbfn, quadruped/ctrnn-cpg, or quadruped/ctrnn without --morphology-seed or --policy")
    if args.supported_walking_objective and not args.diagonal_vision:
        parser.error("--supported-walking-objective requires --diagonal-vision")
    if args.biped_balance and not (
        args.experimental_flat_foot_biped or args.experimental_ankle_biped
    ):
        parser.error("--biped-balance requires an experimental biped model")
    if not args.training_terrain_seeds:
        raise ValueError("at least one training terrain seed is required")
    if not args.training_terrains:
        raise ValueError("at least one training terrain type is required")
    if args.target_speed_m_s <= 0:
        raise ValueError("--target-speed-m-s must be positive")

    morphology_names = (
        ("hexapod", "quadruped", "biped")
        if args.morphology == "all"
        else (args.morphology,)
    )
    controller_names = (
        ("cpg-rbfn", "ctrnn-cpg", "ctrnn")
        if args.controller == "all"
        else (args.controller,)
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "objective_version": (
            "supported-walking-v3" if args.supported_walking_objective else
            "diagonal-vision-v2" if args.diagonal_vision else "speed-track-discrete-v3"
        ),
        "training_terrains": list(args.training_terrains),
        "training_terrain_seeds": list(args.training_terrain_seeds),
        "morphology_seed": args.morphology_seed,
        "experimental_flat_foot_biped": args.experimental_flat_foot_biped,
        "experimental_ankle_biped": args.experimental_ankle_biped,
        "experimental_quadruped_walking": args.experimental_quadruped_walking,
        "supported_walking_objective": args.supported_walking_objective,
        "biped_balance": args.biped_balance,
        "reference_cpg_timing": args.reference_cpg_timing,
        "target_speed_m_s": None if args.diagonal_vision else args.target_speed_m_s,
        "minimum_forward_speed_leg_lengths_s": 0.4 if args.diagonal_vision else None,
        "biped_pitch_reflex": {
            "applied_to": "both hip-flexion targets for all biped controllers",
            "proportional_gain": BIPED_PITCH_REFLEX_KP,
            "derivative_gain": BIPED_PITCH_REFLEX_KD,
        },
        "ankle_balance_feedback": (
            {
                "protocol": BIPED_ANKLE_BALANCE_PROTOCOL,
                "roll_gains": [
                    BIPED_ANKLE_ROLL_REFLEX_KP,
                    BIPED_ANKLE_ROLL_REFLEX_KD,
                ],
                "pitch_gains": [
                    BIPED_ANKLE_PITCH_REFLEX_KP,
                    BIPED_ANKLE_PITCH_REFLEX_KD,
                ],
            }
            if args.experimental_ankle_biped else None
        ),
        "ankle_actuator_model": (
            {
                "kp_Nm_per_rad": BIPED_ANKLE_ACTUATOR_KP,
                "kv_Nm_s_per_rad": BIPED_ANKLE_ACTUATOR_KV,
                "force_limit_Nm": BIPED_ANKLE_ACTUATOR_FORCE_LIMIT,
            }
            if args.experimental_ankle_biped else None
        ),
        "quadruped_postural_reflex": {
            "applied_to": "front/rear hip-flexion and left/right abduction targets, except quadruped walking CTRNN and CTRNN-CPG",
            "pitch_gains": [
                QUADRUPED_PITCH_REFLEX_KP,
                QUADRUPED_PITCH_REFLEX_KD,
            ],
            "roll_gains": [
                QUADRUPED_ROLL_REFLEX_KP,
                QUADRUPED_ROLL_REFLEX_KD,
            ],
        },
        "objective": (
            "per-morphology target 0.4 leg lengths/s; speed window, posture, "
            "diagonal coordination and per-foot step rewards; penalties for "
            "missing gait, foot clearance, progress, raised-terrain foot contact or body support"
            if args.diagonal_vision else (
            "negative mean squared 0.5s-window forward speed error "
            "normalized by 0.05 m/s "
            "- RMS lateral path deviation / leg length "
            "- 20*max(0, RMS lateral path deviation / leg length - 0.25) "
            "- 0.5*heading_error_rms - 100*fall "
            "- 100*posture_failure_fraction "
            "- 5*normalized_minimum_height_deficit "
            "- 0.25*(roll_rms+pitch_rms) "
            "- 0.025*dimensionless_actuator_torque_rms "
            "- 0.5*actuator_force_saturation_fraction"
            )
        ),
        "supported_walking_details": (
            "speed, gait events and raised-foot contact require upright samples without "
            "non-foot ground contact; additional penalty for the fraction of body contact"
            if args.supported_walking_objective else None
        ),
        "runs": [],
    }

    for morphology_index, morphology_name in enumerate(morphology_names):
        training_scenarios = []
        for terrain_name in args.training_terrains:
            for terrain_seed in args.training_terrain_seeds:
                scenario_model, adapter = _build_morphology(
                    morphology_name,
                    terrain_name,
                    terrain_seed,
                    args.physics_dt,
                    args.morphology_seed,
                    args.experimental_flat_foot_biped,
                    args.experimental_ankle_biped,
                    args.experimental_quadruped_walking,
                )
                training_scenarios.append(
                    (
                        scenario_model,
                        terrain_name,
                        terrain_seed,
                    )
                )
        model = training_scenarios[0][0]
        for controller_index, controller_name in enumerate(controller_names):
            iterations = args.iterations
            run_name = f"{controller_name}_{iterations}iter"
            controller = _build_controller(
                controller_name, args.policy, morphology_name,
                args.experimental_quadruped_walking,
            )
            output = args.output_dir / morphology_name / f"{run_name}.json"
            if args.resume:
                status = "Resuming" if output.with_suffix(".progress.json").exists() else "Starting new"
                print(f"{status} {morphology_name}/{controller_name}", flush=True)

            def report_iteration(row: dict[str, Any]) -> None:
                print(json.dumps({
                    "morphology": morphology_name,
                    "controller": controller_name,
                    "iteration": row["iteration"],
                    "best_score": row["best_score"],
                }), flush=True)

            checkpoint = train_controller(
                controller_name,
                controller,
                model,
                adapter,
                output,
                iterations=iterations,
                population=args.population,
                duration=args.duration,
                controller_dt=args.controller_dt,
                seed=(
                    args.seed
                    + morphology_index * 100
                    + controller_index * 10
                    + iterations
                ),
                target_speed_m_s=args.target_speed_m_s,
                training_scenarios=training_scenarios,
                diagonal_vision=args.diagonal_vision,
                supported_walking=args.supported_walking_objective,
                biped_balance=args.biped_balance,
                reference_cpg_timing=args.reference_cpg_timing,
                resume=args.resume,
                on_iteration=report_iteration,
            )
            run = {
                "run_name": run_name,
                "budget": "shared",
                "iterations": iterations,
                "morphology": morphology_name,
                "morphology_model": adapter.model_version,
                "controller": controller_name,
                "checkpoint": str(output),
                "initial_score": checkpoint["training"]["initial_score"],
                "trained_score": checkpoint["training"]["trained_score"],
                "initial_mean_forward_speed_m_s": (
                    checkpoint["training"]["baseline_metrics"][
                        "mean_forward_speed_m_s"
                    ]
                ),
                "trained_mean_forward_speed_m_s": (
                    checkpoint["training"]["trained_metrics"][
                        "mean_forward_speed_m_s"
                    ]
                ),
                "training_fall_fraction": (
                    checkpoint["training"]["trained_metrics"][
                        "fall_fraction_across_training_terrains"
                    ]
                ),
                "training_constraint_pass_fraction": float(
                    sum(
                        scenario["locomotion_constraints_satisfied"]
                        for scenario in checkpoint["training"]["trained_metrics"]["scenario_metrics"]
                    )
                    / len(checkpoint["training"]["trained_metrics"]["scenario_metrics"])
                ),
            }
            summary["runs"].append(run)
            print(json.dumps(run))

    summary_path = args.output_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Training summary: {summary_path}")


if __name__ == "__main__":
    main()
