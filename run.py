from __future__ import annotations

import argparse
import json
from pathlib import Path

from .biped_controller import ModelBasedBipedController
from .controllers import CPG_RBFN, CTRNN, CoupledCTRNN
from .experiment import run_episode
from .generate import make_generated_model
from .hexapod_controller import HexapodWalkingCPG, HexapodWalkingCTRNN, HexapodWalkingCTRNNCPG
from .quadruped_controller import QuadrupedWalkingCPG, QuadrupedWalkingCTRNN, QuadrupedWalkingCTRNNCPG
from .morphology import (
    biped_adapter,
    hexapod_adapter,
    make_biped_model,
    make_articulated_ankle_biped,
    make_flat_foot_standing_biped,
    make_quadruped_model,
    make_walking_quadruped,
    quadruped_adapter,
)
from .training import load_controller_checkpoint
from .world import make_hexapod_model


def _default_policy() -> Path:
    return (
        Path(__file__).resolve().parents[2]
        / "CPG-RBFN-framework"
        / "data"
        / "RL_job_base.json"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MuJoCo neuromechanics experiments.")
    parser.add_argument(
        "--controller",
        choices=("cpg-rbfn", "ctrnn-cpg", "ctrnn", "model-based-biped"),
        default="cpg-rbfn",
    )
    parser.add_argument(
        "--terrain",
        choices=(
            "flat", "ramp", "steps", "rough", "randomized", "randomized_steps"
        ),
        default="flat",
    )
    parser.add_argument(
        "--morphology", choices=("hexapod", "quadruped", "biped"), default="hexapod"
    )
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--physics-dt", type=float, default=0.001)
    parser.add_argument("--controller-dt", type=float, default=0.002)
    parser.add_argument("--characteristic-length-m", type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--morphology-seed", type=int,
        help="Generate a symmetric morphology variant independently of the terrain seed.",
    )
    parser.add_argument("--experimental-flat-foot-biped", action="store_true")
    parser.add_argument("--experimental-ankle-biped", action="store_true")
    parser.add_argument("--experimental-quadruped-walking", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--render", action="store_true")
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

    if args.controller == "model-based-biped":
        if args.morphology != "biped" or not args.experimental_ankle_biped:
            parser.error(
                "model-based-biped requires --morphology biped "
                "and --experimental-ankle-biped"
            )
        if args.checkpoint is not None:
            parser.error("model-based-biped does not load a policy checkpoint")
        controller = None
    elif args.controller == "cpg-rbfn":
        if args.experimental_quadruped_walking:
            controller = QuadrupedWalkingCPG()
        elif args.morphology == "hexapod":
            if args.policy is not None:
                parser.error("hexapod walking uses its own CPG-RBFN; use --checkpoint for trained weights")
            controller = HexapodWalkingCPG()
        else:
            controller = CPG_RBFN(args.policy or _default_policy())
    elif args.controller == "ctrnn-cpg":
        controller = (
            HexapodWalkingCTRNNCPG()
            if args.morphology == "hexapod"
            else QuadrupedWalkingCTRNNCPG()
            if args.experimental_quadruped_walking else CoupledCTRNN()
        )
    else:
        controller = (
            HexapodWalkingCTRNN() if args.morphology == "hexapod"
            else QuadrupedWalkingCTRNN() if args.experimental_quadruped_walking
            else CTRNN()
        )
    if args.morphology_seed is not None:
        model, morphology = make_generated_model(
            args.morphology, args.morphology_seed, terrain=args.terrain,
            terrain_seed=args.seed, timestep=args.physics_dt,
        )
    elif args.morphology == "hexapod":
        model = make_hexapod_model(
            terrain=args.terrain, seed=args.seed, timestep=args.physics_dt
        )
        morphology = hexapod_adapter()
    elif args.morphology == "quadruped":
        if args.experimental_quadruped_walking:
            model, morphology = make_walking_quadruped(
                terrain=args.terrain, seed=args.seed, timestep=args.physics_dt
            )
        else:
            model = make_quadruped_model(
                terrain=args.terrain, seed=args.seed, timestep=args.physics_dt
            )
            morphology = quadruped_adapter()
    elif args.experimental_ankle_biped:
        model, morphology = make_articulated_ankle_biped(
            terrain=args.terrain, seed=args.seed, timestep=args.physics_dt,
        )
    elif args.experimental_flat_foot_biped:
        model, morphology = make_flat_foot_standing_biped(
            terrain=args.terrain, seed=args.seed, timestep=args.physics_dt,
        )
    else:
        model = make_biped_model(
            terrain=args.terrain, seed=args.seed, timestep=args.physics_dt
        )
        morphology = biped_adapter()
    if args.controller == "model-based-biped":
        controller = ModelBasedBipedController(morphology)
    supported_walking = args.controller == "model-based-biped"
    if args.checkpoint is not None:
        load_controller_checkpoint(
            args.controller,
            controller,
            args.checkpoint,
            morphology_name=morphology.name,
            morphology_model=morphology.model_version,
        )
        checkpoint = json.loads(args.checkpoint.read_text(encoding="utf-8"))
        supported_walking = (
            checkpoint.get("training", {}).get("objective_version") == "supported-walking-v3"
        )
    output = args.output or Path(f"results/{args.morphology}_{args.controller}")
    metrics = run_episode(
        model, controller, duration=args.duration,
        controller_dt=args.controller_dt, terrain=args.terrain,
        output=output, render=args.render,
        characteristic_length_m=args.characteristic_length_m,
        morphology=morphology,
        measure_supported_gait=supported_walking,
    )
    metrics.update(
        {
            "controller": args.controller,
            "morphology": args.morphology,
            "morphology_model": morphology.model_version,
            "seed": args.seed,
            "morphology_seed": args.morphology_seed,
            "experimental_flat_foot_biped": args.experimental_flat_foot_biped,
            "experimental_ankle_biped": args.experimental_ankle_biped,
            "experimental_quadruped_walking": args.experimental_quadruped_walking,
            "policy": (
                "quadruped-walking-cpg-rbfn" if args.experimental_quadruped_walking and args.controller == "cpg-rbfn"
                else "hexapod-walking-cpg-rbfn" if args.controller == "cpg-rbfn" and args.morphology == "hexapod"
                else str(args.policy or _default_policy()) if args.controller == "cpg-rbfn"
                else None
            ),
            "actuator_model": {
                "type": "MuJoCo position actuator",
                "kp_Nm_per_rad": morphology.actuator_kp,
                "kv_Nm_s_per_rad": morphology.actuator_kv,
                "force_limit_Nm": morphology.actuator_force_limit,
            },
            "ankle_actuator_model": (
                {
                    "kp_Nm_per_rad": morphology.ankle_actuator_kp,
                    "kv_Nm_s_per_rad": morphology.ankle_actuator_kv,
                    "force_limit_Nm": morphology.ankle_actuator_force_limit,
                }
                if morphology.ankle_actuator_names else None
            ),
        }
    )
    output.with_suffix(".json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
