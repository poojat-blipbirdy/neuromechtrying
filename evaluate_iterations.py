from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .controllers import CPG_RBFN, CTRNN, CoupledCTRNN
from .experiment import run_episode
from .hexapod_controller import HexapodWalkingCPG, HexapodWalkingCTRNN, HexapodWalkingCTRNNCPG
from .morphology import (
    biped_adapter,
    hexapod_adapter,
    make_biped_model,
    make_articulated_ankle_biped,
    make_quadruped_model,
    quadruped_adapter,
)
from .world import make_hexapod_model

def _default_policy() -> Path:
    return (
        Path(__file__).resolve().parents[2]
        / "CPG-RBFN-framework"
        / "data"
        / "RL_job_base.json"
    )


def _build_morphology(
    name: str, terrain: str, seed: int, experimental_ankle_biped: bool = False,
):
    if name == "hexapod":
        return make_hexapod_model(terrain=terrain, seed=seed), hexapod_adapter()
    if name == "quadruped":
        return make_quadruped_model(terrain=terrain, seed=seed), quadruped_adapter()
    if name == "biped":
        if experimental_ankle_biped:
            return make_articulated_ankle_biped(terrain=terrain, seed=seed)
        return make_biped_model(terrain=terrain, seed=seed), biped_adapter()
    raise ValueError(f"unsupported morphology: {name}")


def _build_controller(name: str, policy: Path, morphology: str):
    if name == "cpg-rbfn":
        return HexapodWalkingCPG() if morphology == "hexapod" else CPG_RBFN(policy)
    if name == "ctrnn-cpg":
        return (
            HexapodWalkingCTRNNCPG()
            if morphology == "hexapod" else CoupledCTRNN()
        )
    if name == "ctrnn":
        return HexapodWalkingCTRNN() if morphology == "hexapod" else CTRNN()
    raise ValueError(f"unsupported controller: {name}")


def evaluate_iterations(
    training_dir: Path,
    output: Path,
    *,
    policy_path: Path,
    terrain: str,
    test_seeds: list[int],
    duration: float,
    controller_dt: float,
    experimental_ankle_biped: bool = False,
) -> dict[str, Any]:
    if not test_seeds or duration <= 0 or controller_dt <= 0:
        raise ValueError("test_seeds must be nonempty and durations positive")
    if terrain == "flat":
        raise ValueError("iteration testing must use a held-out non-flat terrain")
    trace_dir = output.with_name(f"{output.stem}_traces").resolve()
    trace_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "evaluation": "best-so-far checkpoint at every training iteration on held-out terrain",
        "terrain": terrain,
        "test_seeds": test_seeds,
        "duration_s": duration,
        "controller_timestep_s": controller_dt,
        "experimental_ankle_biped": experimental_ankle_biped,
        "results": [],
    }

    manifest_path = training_dir / "training_summary.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"training manifest is required for iteration evaluation: {manifest_path}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("objective_version") != "speed-track-discrete-v3":
        raise ValueError("training manifest does not use speed-track-discrete-v3")
    for run in manifest.get("runs", []):
        morphology_name = run["morphology"]
        controller_name = run["controller"]
        checkpoint_path = Path(run["checkpoint"])
        if not checkpoint_path.is_absolute() and not checkpoint_path.is_file():
            checkpoint_path = training_dir / morphology_name / checkpoint_path.name
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"missing checkpoint: {checkpoint_path}")
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("morphology") != morphology_name:
            raise ValueError(f"morphology mismatch in {checkpoint_path}")
        training = checkpoint.get("training", {})
        if training.get("objective_version") != "speed-track-discrete-v3":
            raise ValueError(f"checkpoint has an unexpected objective: {checkpoint_path}")
        history = training["history"]
        iteration_rows = []
        for history_index, history_row in enumerate(history):
            iteration = int(history_row["iteration"])
            iteration_result: dict[str, Any] = {
                "iteration": iteration,
                "training_best_score": float(history_row["best_score"]),
                "training_best_metrics": history_row["best_metrics"],
                "test_by_seed": [],
            }
            for test_seed in test_seeds:
                model, adapter = _build_morphology(
                    morphology_name, terrain, test_seed, experimental_ankle_biped,
                )
                if checkpoint.get("morphology_model") != adapter.model_version:
                    raise ValueError(
                        f"morphology model mismatch for {checkpoint_path}: "
                        f"{checkpoint.get('morphology_model')} != {adapter.model_version}"
                    )
                controller = _build_controller(controller_name, policy_path, morphology_name)
                version = getattr(controller, "controller_version", None)
                if version is not None and checkpoint.get("controller_version") != version:
                    raise ValueError(f"controller version mismatch for {checkpoint_path}")
                controller.set_trainable_parameters(
                    history_row["best_parameters"]
                )
                trace_path: Path | None = None
                if (
                    history_index == len(history) - 1
                    and test_seed == test_seeds[0]
                ):
                    trace_path = (
                        trace_dir
                        / morphology_name
                        / run["run_name"]
                        / f"iteration_{iteration:02d}"
                    )
                metrics = run_episode(
                    model,
                    controller,
                    duration=duration,
                    controller_dt=controller_dt,
                    terrain=terrain,
                    morphology=adapter,
                    output=trace_path,
                )
                test_row: dict[str, Any] = {
                    "seed": test_seed,
                    "metrics": metrics,
                }
                if trace_path is not None:
                    test_row["trace"] = str(trace_path.with_suffix(".npz"))
                iteration_result["test_by_seed"].append(test_row)
            iteration_rows.append(iteration_result)
            print(
                f"{morphology_name:10s} {controller_name:10s} "
                f"{run['budget']:8s} iter={iteration:02d} "
                f"train={history_row['best_score']:+.3f} "
                f"test_v={np_mean_speed(iteration_result['test_by_seed']):+.3f}m/s "
                f"fell={sum(row['metrics']['fell'] for row in iteration_result['test_by_seed'])}/"
                f"{len(iteration_result['test_by_seed'])}"
            )
        summary["results"].append(
            {
                "run_name": run["run_name"],
                "budget": run["budget"],
                "iterations": len(history) - 1,
                "morphology": morphology_name,
                "morphology_model": checkpoint.get("morphology_model"),
                "controller": controller_name,
                "checkpoint": str(checkpoint_path),
                "iterations_data": iteration_rows,
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Iteration evaluation saved: {output}")
    return summary


def np_mean_speed(test_by_seed: list[dict[str, Any]]) -> float:
    return sum(
        row["metrics"]["mean_forward_speed_m_s"] for row in test_by_seed
    ) / len(test_by_seed)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test the best checkpoint from every iteration on held-out terrain seeds."
    )
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--policy", type=Path, default=_default_policy())
    parser.add_argument(
        "--terrain",
        choices=("rough", "randomized_steps", "steps", "ramp"),
        default="rough",
    )
    parser.add_argument("--test-seeds", type=int, nargs="+", default=(101, 202, 303))
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--controller-dt", type=float, default=0.002)
    parser.add_argument("--experimental-ankle-biped", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("neuromechanics/results/iteration_evaluation.json"),
    )
    args = parser.parse_args()
    evaluate_iterations(
        args.training_dir,
        args.output,
        policy_path=args.policy,
        terrain=args.terrain,
        test_seeds=args.test_seeds,
        duration=args.duration,
        controller_dt=args.controller_dt,
        experimental_ankle_biped=args.experimental_ankle_biped,
    )


if __name__ == "__main__":
    main()
