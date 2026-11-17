from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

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


def _morphology(
    name: str, terrain: str, seed: int, morphology_seed: int | None = None,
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
        return make_generated_model(name, morphology_seed, terrain=terrain, terrain_seed=seed)
    if name == "hexapod":
        return make_hexapod_model(terrain=terrain, seed=seed), hexapod_adapter()
    if name == "quadruped":
        if experimental_quadruped_walking:
            return make_walking_quadruped(terrain=terrain, seed=seed)
        return make_quadruped_model(terrain=terrain, seed=seed), quadruped_adapter()
    if name == "biped":
        if experimental_ankle_biped:
            return make_articulated_ankle_biped(terrain=terrain, seed=seed)
        if experimental_flat_foot_biped:
            return make_flat_foot_standing_biped(terrain=terrain, seed=seed)
        return make_biped_model(terrain=terrain, seed=seed), biped_adapter()
    raise ValueError(f"unsupported morphology: {name}")


def _controller(
    name: str, policy: Path | None, morphology: str,
    experimental_quadruped_walking: bool = False,
):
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
        return (
            HexapodWalkingCTRNNCPG()
            if morphology == "hexapod"
            else QuadrupedWalkingCTRNNCPG()
            if morphology == "quadruped" and experimental_quadruped_walking
            else CoupledCTRNN()
        )
    if name == "ctrnn":
        return (
            HexapodWalkingCTRNN() if morphology == "hexapod"
            else QuadrupedWalkingCTRNN()
            if morphology == "quadruped" and experimental_quadruped_walking
            else CTRNN()
        )
    raise ValueError(f"unsupported controller: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate trained and baseline controllers by morphology."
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
    parser.add_argument(
        "--terrain",
        choices=(
            "flat", "ramp", "steps", "rough", "randomized", "randomized_steps"
        ),
        default="flat",
    )
    parser.add_argument(
        "--training-dir",
        type=Path,
        action="append",
        help="Checkpoint directory; repeat to combine separately trained morphology runs.",
    )
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--controller-dt", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--morphology-seed", type=int,
        help="Evaluate a seeded symmetric morphology variant.",
    )
    parser.add_argument("--experimental-flat-foot-biped", action="store_true")
    parser.add_argument("--experimental-ankle-biped", action="store_true")
    parser.add_argument("--experimental-quadruped-walking", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("neuromechanics/results/training/evaluation.json"))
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
    training_dirs = args.training_dir or [Path("neuromechanics/results/training")]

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
    results: list[dict[str, Any]] = []
    for morphology_name in morphology_names:
        model, adapter = _morphology(
            morphology_name, args.terrain, args.seed, args.morphology_seed,
            args.experimental_flat_foot_biped,
            args.experimental_ankle_biped,
            args.experimental_quadruped_walking,
        )
        for controller_name in controller_names:
            checkpoint_paths = []
            for directory in training_dirs:
                morphology_dir = directory / morphology_name
                legacy_checkpoint = morphology_dir / f"{controller_name}.json"
                if legacy_checkpoint.is_file():
                    checkpoint_paths.append(legacy_checkpoint)
                else:
                    checkpoint_paths.extend(
                        sorted(morphology_dir.glob(f"{controller_name}_*iter.json"))
                    )
            if not checkpoint_paths:
                raise FileNotFoundError(
                    f"no checkpoint found for {morphology_name}/{controller_name} "
                    f"in {training_dirs}"
                )
            if len(checkpoint_paths) > 1:
                raise ValueError(
                    f"multiple checkpoints found for {morphology_name}/{controller_name}: "
                    f"{checkpoint_paths}"
                )
            checkpoint_path = checkpoint_paths[0]
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            supported_walking = (
                checkpoint.get("training", {}).get("objective_version") == "supported-walking-v3"
            )
            trained_controller = _controller(
                controller_name, args.policy, morphology_name,
                args.experimental_quadruped_walking,
            )
            load_controller_checkpoint(
                controller_name,
                trained_controller,
                checkpoint_path,
                morphology_name=morphology_name,
                morphology_model=adapter.model_version,
            )
            baseline_controller = _controller(
                controller_name, args.policy, morphology_name,
                args.experimental_quadruped_walking,
            )
            baseline_controller.sensory_protocol = trained_controller.sensory_protocol
            baseline_controller.balance_protocol = trained_controller.balance_protocol
            if isinstance(baseline_controller, CPG_RBFN):
                baseline_controller.timing_protocol = trained_controller.timing_protocol
            baseline = run_episode(
                model,
                baseline_controller,
                duration=args.duration,
                controller_dt=args.controller_dt,
                terrain=args.terrain,
                morphology=adapter,
                measure_supported_gait=supported_walking,
            )
            trained = run_episode(
                model,
                trained_controller,
                duration=args.duration,
                controller_dt=args.controller_dt,
                terrain=args.terrain,
                morphology=adapter,
                measure_supported_gait=supported_walking,
            )
            result = {
                "morphology": morphology_name,
                "morphology_model": adapter.model_version,
                "controller": controller_name,
                "terrain": args.terrain,
                "duration_s": args.duration,
                "checkpoint": str(checkpoint_path),
                "baseline": baseline,
                "trained": trained,
            }
            results.append(result)
            print(
                f"{morphology_name:8s} {controller_name:10s} "
                f"baseline_dx={baseline['distance_x_m']:+.3f}m "
                f"trained_dx={trained['distance_x_m']:+.3f}m "
                f"fall={trained['fell']}"
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "evaluation": "single-seed paired baseline and morphology-specific trained policies",
                "seed": args.seed,
                "morphology_seed": args.morphology_seed,
                "experimental_flat_foot_biped": args.experimental_flat_foot_biped,
                "experimental_ankle_biped": args.experimental_ankle_biped,
                "experimental_quadruped_walking": args.experimental_quadruped_walking,
                "results": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Evaluation saved: {args.output}")


if __name__ == "__main__":
    main()
