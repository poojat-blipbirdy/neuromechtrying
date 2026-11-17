from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mujoco
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from .controllers import CPG_RBFN, CTRNN, CoupledCTRNN
from .experiment import run_episode
from .generate import make_generated_model
from .hexapod_controller import HexapodWalkingCPG, HexapodWalkingCTRNN, HexapodWalkingCTRNNCPG
from .morphology import (
    biped_adapter,
    hexapod_adapter,
    make_biped_model,
    make_articulated_ankle_biped,
    make_flat_foot_standing_biped,
    make_quadruped_model,
    quadruped_adapter,
)
from .training import load_controller_checkpoint
from .world import make_hexapod_model

MORPHOLOGIES = ("hexapod", "quadruped", "biped")
CONTROLLERS = ("cpg-rbfn", "ctrnn-cpg", "ctrnn")
COLORS = {
    "cpg-rbfn": "#2673b8",
    "ctrnn-cpg": "#ed9b27",
    "ctrnn": "#4b9b68",
}


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _build_morphology(
    name: str, terrain: str, seed: int, morphology_seed: int | None = None,
    experimental_flat_foot_biped: bool = False,
    experimental_ankle_biped: bool = False,
):
    if experimental_flat_foot_biped and experimental_ankle_biped:
        raise ValueError("experimental biped model options are mutually exclusive")
    if (experimental_flat_foot_biped or experimental_ankle_biped) and morphology_seed is not None:
        raise ValueError("experimental biped models cannot be combined with a morphology seed")
    if morphology_seed is not None:
        return make_generated_model(name, morphology_seed, terrain=terrain, terrain_seed=seed)
    if name == "hexapod":
        return make_hexapod_model(terrain=terrain, seed=seed), hexapod_adapter()
    if name == "quadruped":
        return make_quadruped_model(terrain=terrain, seed=seed), quadruped_adapter()
    if name == "biped":
        if experimental_ankle_biped:
            return make_articulated_ankle_biped(terrain=terrain, seed=seed)
        if experimental_flat_foot_biped:
            return make_flat_foot_standing_biped(terrain=terrain, seed=seed)
        return make_biped_model(terrain=terrain, seed=seed), biped_adapter()
    raise ValueError(f"unsupported morphology: {name}")


def _validate_sources(
    training_dirs: list[Path], evaluation: dict[str, Any]
) -> tuple[
    dict[tuple[str, str], list[dict[str, Any]]],
    dict[tuple[str, str, int], dict[str, Any]],
    list[int],
    str,
]:
    histories: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for morphology in MORPHOLOGIES:
        for controller in CONTROLLERS:
            checkpoint_paths = [
                directory / morphology / f"{controller}.json"
                for directory in training_dirs
                if (directory / morphology / f"{controller}.json").is_file()
            ]
            if len(checkpoint_paths) != 1:
                raise FileNotFoundError(
                    f"expected one checkpoint for {morphology}/{controller}, "
                    f"found {checkpoint_paths}"
                )
            checkpoint = _read_json(checkpoint_paths[0])
            training = checkpoint.get("training", {})
            if training.get("objective_version") != "forward-upright-straight-v4":
                raise ValueError(
                    f"{checkpoint_paths[0]} does not use the upright/straight objective"
                )
            history = training.get("history", [])
            if not history or any("candidate_scores" not in row for row in history):
                raise ValueError(
                    f"{checkpoint_paths[0]} lacks per-candidate iteration scores"
                )
            histories[(morphology, controller)] = history

    evaluation_rows = {
        (row["morphology"], row["controller"]): row
        for row in evaluation.get("results", [])
    }
    expected = {
        (morphology, controller)
        for morphology in MORPHOLOGIES
        for controller in CONTROLLERS
    }
    if evaluation_rows.keys() != expected:
        raise ValueError("iteration evaluation must contain all 9 model/controller pairs")
    test_seeds = [int(seed) for seed in evaluation["test_seeds"]]
    terrain = str(evaluation["terrain"])
    traces: dict[tuple[str, str, int], dict[str, Any]] = {}
    for morphology, controller in expected:
        rows = evaluation_rows[(morphology, controller)]["iterations"]
        if len(rows) != len(histories[(morphology, controller)]):
            raise ValueError(
                f"iteration count mismatch for {morphology}/{controller}"
            )
        for row in rows:
            iteration = int(row["iteration"])
            seed_row = next(
                (
                    seed_record
                    for seed_record in row["test_by_seed"]
                    if int(seed_record["seed"]) == test_seeds[0]
                ),
                None,
            )
            if seed_row is None or "trace" not in seed_row:
                raise ValueError(
                    f"missing animation trace for {morphology}/{controller}/"
                    f"iteration {iteration}"
                )
            trace_path = Path(seed_row["trace"])
            if not trace_path.is_absolute():
                trace_path = args_evaluation_parent(evaluation, trace_path)
            if not trace_path.is_file():
                raise FileNotFoundError(f"missing animation trace: {trace_path}")
            with np.load(trace_path) as trace:
                traces[(morphology, controller, iteration)] = {
                    "time": trace["time"].copy(),
                    "qpos": trace["qpos"].copy(),
                }
    return histories, traces, test_seeds, terrain


def _training_animation(
    axes: dict[tuple[str, str], Any],
    histories: dict[tuple[str, str], list[dict[str, Any]]],
    progress_iteration: int,
) -> None:
    for key, history in histories.items():
        ax = axes[key]
        ax.clear()
        iterations = np.asarray([int(row["iteration"]) for row in history])
        best_scores = np.asarray([float(row["best_score"]) for row in history])
        visible = iterations <= progress_iteration
        ax.plot(
            iterations[visible],
            best_scores[visible],
            color=COLORS[key[1]],
            marker="o",
            markersize=3,
            linewidth=1.8,
            label="best-so-far",
        )
        row = history[progress_iteration]
        candidate_scores = np.asarray(row["candidate_scores"], dtype=float)
        if candidate_scores.size:
            jitter = np.linspace(-0.12, 0.12, candidate_scores.size)
            ax.scatter(
                progress_iteration + jitter,
                candidate_scores,
                s=12,
                alpha=0.65,
                color="#7b3294",
                label="candidate scores",
            )
        values = np.concatenate((best_scores[visible], candidate_scores))
        finite_values = values[np.isfinite(values)]
        if finite_values.size:
            low, high = float(finite_values.min()), float(finite_values.max())
            padding = max(0.1, 0.12 * (high - low))
            overall = np.concatenate(
                [
                    np.asarray(
                        [score for item in history for score in item["candidate_scores"]],
                        dtype=float,
                    ),
                    best_scores,
                ]
            )
            overall = overall[np.isfinite(overall)]
            ax.set_ylim(
                min(float(overall.min()), low) - padding,
                max(float(overall.max()), high) + padding,
            )
        ax.set_xlim(-0.5, len(history) - 0.4)
        ax.set_title(f"{key[0].title()} · {key[1]}")
        ax.set_xlabel("Training iteration" if key[0] == "biped" else "")
        ax.set_ylabel("Episode objective" if key[1] == "cpg-rbfn" else "")
        ax.grid(True, alpha=0.25)
        if key == ("hexapod", "cpg-rbfn"):
            ax.legend(frameon=False, fontsize=7)


def _render_frame(
    renderer: mujoco.Renderer,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera: mujoco.MjvCamera,
    qpos: np.ndarray,
    root_qpos_address: int,
) -> np.ndarray:
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    camera.lookat[:] = qpos[root_qpos_address:root_qpos_address + 3]
    renderer.update_scene(data, camera=camera)
    return renderer.render()


def make_animation(
    histories: dict[tuple[str, str], list[dict[str, Any]]],
    traces: dict[tuple[str, str, int], dict[str, Any]],
    evaluation: dict[str, Any],
    *,
    fps: int,
    width: int,
    height: int,
) -> FuncAnimation:
    terrain = evaluation["terrain"]
    seed = int(evaluation["test_seeds"][0])
    duration = float(evaluation["duration_s"])
    max_iteration = max(
        int(row["iteration"])
        for history in histories.values()
        for row in history
    )
    train_frames_per_iteration = 3
    train_frames = (max_iteration + 1) * train_frames_per_iteration
    test_frames_per_iteration = max(2, round(duration * fps))
    test_frames = (max_iteration + 1) * test_frames_per_iteration
    figure, grid = plt.subplots(3, 3, figsize=(12, 8))
    axes = {
        (morphology, controller): grid[i, j]
        for i, morphology in enumerate(MORPHOLOGIES)
        for j, controller in enumerate(CONTROLLERS)
    }
    figure.subplots_adjust(top=0.91, bottom=0.15, hspace=0.48, wspace=0.3)
    status_text = figure.text(0.5, 0.025, "", ha="center", fontsize=9)

    models: dict[str, tuple[Any, Any]] = {}
    renderers: dict[str, mujoco.Renderer] = {}
    cameras: dict[str, mujoco.MjvCamera] = {}
    data_by_morphology: dict[str, mujoco.MjData] = {}
    for morphology in MORPHOLOGIES:
        model, adapter = _build_morphology(morphology, terrain, seed)
        models[morphology] = (model, adapter)
        renderer = mujoco.Renderer(model, height=height, width=width)
        renderers[morphology] = renderer
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.distance = {"hexapod": 1.4, "quadruped": 1.5, "biped": 1.8}[morphology]
        camera.azimuth = 135
        camera.elevation = -18
        cameras[morphology] = camera
        data_by_morphology[morphology] = mujoco.MjData(model)
        for controller in CONTROLLERS:
            axes[(morphology, controller)].set_xticks([])
            axes[(morphology, controller)].set_yticks([])

    def update(frame: int):
        if frame < train_frames:
            iteration = min(
                max_iteration, frame // train_frames_per_iteration
            )
            _training_animation(
                axes, histories, iteration
            )
            figure.suptitle(
                f"Training: candidate scores and best-so-far · iteration {iteration}/{max_iteration}",
                fontsize=15,
            )
            status_text.set_text(
                "Each point is a candidate episode in this ES iteration; "
                "training objective rewards straight, upright forward progress."
            )
            return []

        test_frame = frame - train_frames
        iteration = min(
            max_iteration, test_frame // test_frames_per_iteration
        )
        time_index = test_frame % test_frames_per_iteration
        sim_time = duration * time_index / max(1, test_frames_per_iteration - 1)
        figure.suptitle(
            f"Held-out terrain test: {terrain}, seed {seed} · best checkpoint after iteration {iteration}",
            fontsize=15,
        )
        metric_rows = {
            (row["morphology"], row["controller"]): row
            for row in evaluation["results"]
        }
        for morphology in MORPHOLOGIES:
            model, adapter = models[morphology]
            renderer = renderers[morphology]
            data = data_by_morphology[morphology]
            camera = cameras[morphology]
            root_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, adapter.root_joint_name
            )
            if root_id < 0:
                raise ValueError(f"{morphology} model is missing its root joint")
            root_address = int(model.jnt_qposadr[root_id])
            for controller in CONTROLLERS:
                key = (morphology, controller)
                ax = axes[key]
                ax.clear()
                ax.set_xticks([])
                ax.set_yticks([])
                trace = traces[(morphology, controller, iteration)]
                index = min(
                    len(trace["time"]) - 1,
                    round(sim_time / trace["time"][-1] * (len(trace["time"]) - 1)),
                )
                image = _render_frame(
                    renderer,
                    model,
                    data,
                    camera,
                    trace["qpos"][index],
                    root_address,
                )
                ax.imshow(image)
                iter_result = next(
                    row
                    for row in metric_rows[key]["iterations"]
                    if int(row["iteration"]) == iteration
                )
                seed_result = next(
                    row
                    for row in iter_result["test_by_seed"]
                    if int(row["seed"]) == seed
                )
                metrics = seed_result["metrics"]
                fell = bool(metrics["fell"])
                straightness_failed = (
                    not metrics["straightness_constraint_satisfied"]
                )
                result_label = (
                    "FALL" if fell else "STRAIGHTNESS VIOLATION"
                    if straightness_failed else "upright/straight"
                )
                ax.set_title(
                    f"{morphology.title()} · {controller} · i{iteration}\n"
                    f"dx={metrics['distance_x_m']:+.2f} "
                    f"dy={metrics['distance_y_m']:+.2f} "
                    f"latRMS/L={metrics['lateral_deviation_rms_per_leg_length']:.2f} "
                    f"{result_label}",
                    color="#b71c1c" if fell else (
                        "#c27400" if straightness_failed else COLORS[controller]
                    ),
                    fontsize=7,
                )
        status_text.set_text(
            f"Test rollout {sim_time:.1f}/{duration:.1f}s · "
            f"upright: height ≥0.10m and |roll|, |pitch| ≤60° for ≥95%; "
            "straight: lateral RMS ≤0.25 leg lengths."
        )
        return []

    animation = FuncAnimation(
        figure,
        update,
        frames=train_frames + test_frames,
        interval=1000 / fps,
        blit=False,
        repeat=False,
        cache_frame_data=False,
    )
    animation._renderers_to_close = renderers
    animation._figure_to_close = figure
    return animation


def args_evaluation_parent(evaluation: dict[str, Any], path: Path) -> Path:
    source = evaluation.get("_source_path")
    if source is None:
        raise ValueError("relative trace paths require the evaluation file path")
    return Path(source).parent / path


def _validate_replay_metrics(
    actual: dict[str, Any], saved: dict[str, Any], label: str
) -> None:
    if (
        not np.isclose(
            actual["distance_x_m"], saved["distance_x_m"], atol=1e-5, rtol=1e-5
        )
        or actual["fell"] != saved["fell"]
    ):
        raise ValueError(
            f"training replay differs from saved metrics for {label}: "
            f"distance {actual['distance_x_m']} vs {saved['distance_x_m']}, "
            f"fall {actual['fell']} vs {saved['fell']}"
        )


def _regular_walking_failures(metrics: dict[str, Any]) -> list[str]:
    failures = []
    if not metrics["locomotion_constraints_satisfied"]:
        failures.append("locomotion constraints")
    if metrics["posture_failure_fraction"] > 0:
        failures.append("posture")
    if not metrics["straightness_constraint_satisfied"]:
        failures.append("straightness")
    if metrics.get(
        "supported_foot_clearance_constraint_satisfied",
        metrics["foot_clearance_constraint_satisfied"],
    ) is not True:
        failures.append("foot clearance")
    touchdowns = np.asarray(metrics.get(
        "supported_ground_touchdowns_per_foot", metrics["ground_touchdowns_per_foot"],
    ), dtype=int)
    liftoffs = np.asarray(metrics.get(
        "supported_ground_liftoffs_per_foot", metrics["ground_liftoffs_per_foot"],
    ), dtype=int)
    if (
        touchdowns.size == 0
        or touchdowns.shape != liftoffs.shape
        or np.any(touchdowns < 2)
        or np.any(liftoffs < 2)
    ):
        failures.append("repeated steps")
    speeds = np.asarray(metrics.get(
        "supported_window_forward_speed_m_s", metrics["window_forward_speed_m_s"],
    ), dtype=float)
    length = float(metrics["characteristic_leg_length_m"])
    if (
        speeds.size < 2
        or not np.all(np.isfinite(speeds))
        or not np.isfinite(length)
        or length <= 0
        or np.any(np.abs(speeds[1:] / length - 0.4) > 0.1)
    ):
        failures.append("steady forward speed")
    return failures


def _training_replay_indices(history_length: int, maximum: int) -> list[int]:
    if history_length <= 0 or maximum < 2:
        raise ValueError("history must be nonempty and maximum replays must be at least two")
    return np.linspace(
        0, history_length - 1, min(history_length, maximum), dtype=int,
    ).tolist()


def make_trained_policies_animation(
    checkpoint_dir: Path,
    output: Path,
    *,
    terrain: str,
    seed: int,
    duration: float,
    controller_dt: float,
    fps: int,
    width: int,
    height: int,
    policy_path: Path,
    training_through_testing: bool = False,
    training_seed: int = 11,
    morphology_seed: int | None = None,
    experimental_flat_foot_biped: bool = False,
    experimental_ankle_biped: bool = False,
    require_regular_walking: bool = False,
    max_training_replays: int = 9,
) -> dict[str, Any]:
    if duration <= 0 or controller_dt <= 0:
        raise ValueError("duration and controller_dt must be positive")

    models = {
        (morphology, episode_seed): _build_morphology(
            morphology, terrain, episode_seed, morphology_seed,
            experimental_flat_foot_biped, experimental_ankle_biped,
        )
        for morphology in MORPHOLOGIES
        for episode_seed in (
            {training_seed, seed} if training_through_testing else {seed}
        )
    }
    for model, _ in models.values():
        model.vis.headlight.ambient[:] = (0.55, 0.55, 0.55)
        model.vis.headlight.diffuse[:] = (0.8, 0.8, 0.8)
    traces: dict[tuple[str, str, str, int], dict[str, np.ndarray]] = {}
    metrics_by_pair: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    histories: dict[tuple[str, str], list[dict[str, Any]]] = {}
    checkpoint_paths: dict[tuple[str, str], Path] = {}
    training_duration: float | None = None
    with tempfile.TemporaryDirectory(prefix="neuromechanics-animation-") as temp_dir:
        for morphology in MORPHOLOGIES:
            _, adapter = models[(morphology, seed)]
            for controller_name in CONTROLLERS:
                checkpoint_matches = sorted(
                    (checkpoint_dir / morphology).glob(
                        f"{controller_name}_*iter.json"
                    )
                )
                if len(checkpoint_matches) != 1:
                    raise FileNotFoundError(
                        f"expected one iteration checkpoint for "
                        f"{morphology}/{controller_name} under {checkpoint_dir}, "
                        f"found {checkpoint_matches}"
                    )
                if controller_name == "cpg-rbfn":
                    controller = HexapodWalkingCPG() if morphology == "hexapod" else CPG_RBFN(policy_path)
                elif controller_name == "ctrnn-cpg":
                    controller = (
                        HexapodWalkingCTRNNCPG()
                        if morphology == "hexapod" else CoupledCTRNN()
                    )
                else:
                    controller = HexapodWalkingCTRNN() if morphology == "hexapod" else CTRNN()
                load_controller_checkpoint(
                    controller_name,
                    controller,
                    checkpoint_matches[0],
                    morphology_name=morphology,
                    morphology_model=adapter.model_version,
                )
                pair = (morphology, controller_name)
                checkpoint_paths[pair] = checkpoint_matches[0]
                checkpoint = _read_json(checkpoint_matches[0])
                training = checkpoint["training"]
                history = training["history"]
                if not history:
                    raise ValueError(f"empty training history for {pair}")
                histories[pair] = history
                episodes = []
                if training_through_testing:
                    if seed in training["training_terrain_seeds"]:
                        raise ValueError(f"test seed {seed} was used for training")
                    if not any(
                        scenario["terrain"] == terrain
                        and scenario["seed"] == training_seed
                        for scenario in training["training_terrain_scenarios"]
                    ):
                        raise ValueError(
                            f"{pair} was not trained on {terrain} seed {training_seed}"
                        )
                    episode_duration = float(training["rollout_duration_s"])
                    if training_duration is None:
                        training_duration = episode_duration
                    if training_duration != episode_duration:
                        raise ValueError("training rollout durations must match")
                    if not np.isclose(
                        training["controller_timestep_s"], controller_dt
                    ):
                        raise ValueError("controller timestep differs from training")
                    if [row["iteration"] for row in history] != list(
                        range(len(history))
                    ):
                        raise ValueError(f"nonconsecutive training history for {pair}")
                    if history[-1]["best_parameters"] != checkpoint["parameters"]:
                        raise ValueError(
                            f"final training history does not match {pair} checkpoint"
                        )
                    replay_indices = _training_replay_indices(len(history), max_training_replays)
                    for row in (history[index] for index in replay_indices):
                        episodes.append(
                            (
                                "training", row["iteration"], row["best_parameters"],
                                training_seed, episode_duration,
                            )
                        )
                episodes.append(
                    ("test", len(history) - 1, checkpoint["parameters"], seed, duration)
                )
                for (
                    phase, iteration, parameters, episode_seed, episode_duration
                ) in episodes:
                    controller.set_trainable_parameters(parameters)
                    episode_model, _ = models[(morphology, episode_seed)]
                    trace_path = Path(temp_dir) / (
                        f"{morphology}_{controller_name}_{phase}_{iteration}"
                    )
                    key = (morphology, controller_name, phase, iteration)
                    metrics_by_pair[key] = run_episode(
                        episode_model,
                        controller,
                        duration=episode_duration,
                        controller_dt=controller_dt,
                        terrain=terrain,
                        morphology=adapter,
                        output=trace_path,
                        measure_supported_gait=(
                            training.get("objective_version") == "supported-walking-v3"
                        ),
                    )
                    if phase == "training":
                        scenarios = [
                            item
                            for item in history[iteration]["best_metrics"]["scenario_metrics"]
                            if item["terrain"] == terrain
                            and item["terrain_seed"] == training_seed
                        ]
                        if len(scenarios) != 1:
                            raise ValueError(
                                f"missing unique saved training metrics for {key}"
                            )
                        _validate_replay_metrics(metrics_by_pair[key], scenarios[0], str(key))
                    with np.load(trace_path.with_suffix(".npz")) as trace:
                        traces[key] = {
                            "time": trace["time"].copy(),
                            "qpos": trace["qpos"].copy(),
                        }

    if require_regular_walking:
        failures = {
            f"{morphology}/{controller}": reasons
            for (morphology, controller, phase, _), metrics in metrics_by_pair.items()
            if phase == "test"
            for reasons in [_regular_walking_failures(metrics)]
            if reasons
        }
        if failures:
            raise ValueError(f"held-out policies do not meet regular-walking criteria: {failures}")

    iteration_count = len(next(iter(histories.values())))
    if training_through_testing and any(
        len(history) != iteration_count for history in histories.values()
    ):
        raise ValueError("all training histories must have the same number of iterations")
    replay_indices = (
        _training_replay_indices(iteration_count, max_training_replays)
        if training_through_testing else []
    )
    training_frames = (
        max(2, round(training_duration * fps)) if training_duration is not None else 0
    )
    test_frames = max(2, round(duration * fps))
    frame_count = training_frames * len(replay_indices) + test_frames

    figure, grid = plt.subplots(3, 3, figsize=(12, 8))
    axes = {
        (morphology, controller): grid[i, j]
        for i, morphology in enumerate(MORPHOLOGIES)
        for j, controller in enumerate(CONTROLLERS)
    }
    figure.subplots_adjust(top=0.88, bottom=0.06, hspace=0.32, wspace=0.12)
    figure.text(
        0.5, 0.01,
        (
            "Replayed best-so-far policies; score averages training scenarios. "
            if training_through_testing else ""
        ) + "All displayed metrics describe the full episode.",
        ha="center", fontsize=8,
    )
    images: dict[tuple[str, str], Any] = {}
    for pair, ax in axes.items():
        images[pair] = ax.imshow(np.zeros((height, width, 3), dtype=np.uint8))
        ax.set_xticks([])
        ax.set_yticks([])

    renderers: dict[tuple[str, int], mujoco.Renderer] = {}
    cameras: dict[str, mujoco.MjvCamera] = {}
    data_by_model: dict[tuple[str, int], mujoco.MjData] = {}
    root_addresses: dict[str, int] = {}
    for (morphology, episode_seed), (model, adapter) in models.items():
        renderers[(morphology, episode_seed)] = mujoco.Renderer(
            model, height=height, width=width
        )
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.distance = {"hexapod": 1.4, "quadruped": 1.5, "biped": 1.8}[
            morphology
        ]
        camera.azimuth = 135
        camera.elevation = -18
        cameras[morphology] = camera
        data_by_model[(morphology, episode_seed)] = mujoco.MjData(model)
        root_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, adapter.root_joint_name
        )
        if root_id < 0:
            raise ValueError(f"{morphology} model is missing its root joint")
        root_addresses[morphology] = int(model.jnt_qposadr[root_id])

    def update(frame: int):
        if training_frames and frame < training_frames * len(replay_indices):
            phase = "training"
            iteration = replay_indices[frame // training_frames]
            phase_frame = frame % training_frames
            episode_seed = training_seed
            episode_duration = training_duration
            phase_frames = training_frames
        else:
            phase = "test"
            iteration = iteration_count - 1
            phase_frame = frame - training_frames * len(replay_indices)
            episode_seed = seed
            episode_duration = duration
            phase_frames = test_frames
        assert episode_duration is not None
        sim_time = episode_duration * phase_frame / (phase_frames - 1)
        for morphology in MORPHOLOGIES:
            model, _ = models[(morphology, episode_seed)]
            for controller_name in CONTROLLERS:
                pair = (morphology, controller_name)
                pair_iteration = (
                    iteration if phase == "training" else len(histories[pair]) - 1
                )
                key = (morphology, controller_name, phase, pair_iteration)
                trace = traces[key]
                index = min(
                    len(trace["time"]) - 1,
                    round(sim_time / trace["time"][-1] * (len(trace["time"]) - 1)),
                )
                images[pair].set_data(
                    _render_frame(
                        renderers[(morphology, episode_seed)],
                        model,
                        data_by_model[(morphology, episode_seed)],
                        cameras[morphology],
                        trace["qpos"][index],
                        root_addresses[morphology],
                    )
                )
                metrics = metrics_by_pair[key]
                score = (
                    f" · train score={histories[pair][iteration]['best_score']:+.1f}"
                    if phase == "training" else ""
                )
                body_support = metrics["nonfoot_ground_contact_fraction"] > 0.01
                outcome = (
                    "FALL" if metrics["fell"] else "body contact" if body_support else "no fall"
                )
                clearance = metrics["foot_clearance_constraint_satisfied"]
                lift = "n/a" if clearance is None else "yes" if clearance else "no"
                axes[pair].set_title(
                    f"{morphology.title()} · {controller_name}{score}\n"
                    f"vx={metrics['mean_forward_speed_m_s']:+.2f} m/s · {outcome} · "
                    f"tile feet={metrics['raised_terrain_foot_contact_fraction']:.0%}\n"
                    f"gait={metrics['gait_coordination_fraction']:.0%} · lift={lift} · "
                    f"criteria={'PASS' if metrics['locomotion_constraints_satisfied'] else 'FAIL'}",
                    color="#b71c1c" if metrics["fell"] or body_support else COLORS[controller_name],
                    fontsize=7,
                )
        if phase == "training":
            title = (
                f"Training replay: best-so-far iteration {iteration}/{iteration_count - 1} "
                f"· {terrain} seed {episode_seed}"
            )
        else:
            label = "Held-out test" if training_through_testing else "Final checkpoint"
            title = f"{label} · {terrain} seed {episode_seed}"
        figure.suptitle(
            f"{title} · {sim_time:.1f}/{episode_duration:.1f} s",
            fontsize=13, fontweight="bold",
        )
        return list(images.values())

    animation = FuncAnimation(
        figure,
        update,
        frames=frame_count,
        interval=1000 / fps,
        blit=False,
        repeat=False,
        cache_frame_data=False,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        animation.save(output, writer=PillowWriter(fps=fps), dpi=72)
    finally:
        for renderer in renderers.values():
            renderer.close()
        plt.close(figure)

    summary = {
        "terrain": terrain,
        "seed": seed,
        "duration_s": duration,
        "fps": fps,
        "training_replays": training_through_testing,
        "training_seed": training_seed if training_through_testing else None,
        "morphology_seed": morphology_seed,
        "experimental_flat_foot_biped": experimental_flat_foot_biped,
        "experimental_ankle_biped": experimental_ankle_biped,
        "training_iterations": iteration_count - 1 if training_through_testing else None,
        "replayed_training_iterations": replay_indices,
        "results": [
            {
                "morphology": morphology,
                "controller": controller,
                "checkpoint": str(checkpoint_paths[(morphology, controller)]),
                "mean_forward_speed_m_s": metrics_by_pair[
                    (morphology, controller, "test", len(histories[(morphology, controller)]) - 1)
                ]["mean_forward_speed_m_s"],
                "distance_x_m": metrics_by_pair[
                    (morphology, controller, "test", len(histories[(morphology, controller)]) - 1)
                ]["distance_x_m"],
                "fell": metrics_by_pair[
                    (morphology, controller, "test", len(histories[(morphology, controller)]) - 1)
                ]["fell"],
            }
            for morphology in MORPHOLOGIES
            for controller in CONTROLLERS
        ],
    }
    output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Animate trained locomotion policies."
    )
    parser.add_argument("--training-dir", type=Path, action="append", default=[])
    parser.add_argument("--iteration-evaluation", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--training-through-testing", action="store_true")
    parser.add_argument(
        "--require-regular-walking", action="store_true",
        help="Refuse to render unless all nine held-out episodes meet the regular-walking criteria.",
    )
    parser.add_argument("--training-seed", type=int, default=11)
    parser.add_argument("--max-training-replays", type=int, default=9)
    parser.add_argument(
        "--morphology-seed", type=int,
        help="Animate checkpoints for a seeded symmetric morphology variant.",
    )
    parser.add_argument("--experimental-flat-foot-biped", action="store_true")
    parser.add_argument("--experimental-ankle-biped", action="store_true")
    parser.add_argument("--terrain", choices=("randomized", "randomized_steps", "rough", "steps"), default="randomized")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--controller-dt", type=float, default=0.002)
    parser.add_argument("--policy", type=Path, default=Path(__file__).resolve().parents[2] / "CPG-RBFN-framework" / "data" / "RL_job_base.json")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("neuromechanics/results/training_testing_iterations.gif"),
    )
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    args = parser.parse_args()
    if args.experimental_flat_foot_biped and args.experimental_ankle_biped:
        parser.error("experimental biped model options are mutually exclusive")
    if (args.experimental_flat_foot_biped or args.experimental_ankle_biped) and args.morphology_seed is not None:
        parser.error("experimental biped models cannot be combined with --morphology-seed")
    if args.fps <= 0 or args.width <= 0 or args.height <= 0:
        raise ValueError("fps, width, and height must be positive")
    if args.checkpoint_dir is not None:
        if args.iteration_evaluation is not None:
            raise ValueError(
                "use --checkpoint-dir or --iteration-evaluation, not both"
            )
        summary = make_trained_policies_animation(
            args.checkpoint_dir,
            args.output,
            terrain=args.terrain,
            seed=args.seed,
            duration=args.duration,
            controller_dt=args.controller_dt,
            fps=args.fps,
            width=args.width,
            height=args.height,
            policy_path=args.policy,
            training_through_testing=args.training_through_testing,
            training_seed=args.training_seed,
            morphology_seed=args.morphology_seed,
            experimental_flat_foot_biped=args.experimental_flat_foot_biped,
            experimental_ankle_biped=args.experimental_ankle_biped,
            require_regular_walking=args.require_regular_walking,
            max_training_replays=args.max_training_replays,
        )
        print(
            f"Animation saved: {args.output} "
            f"({len(summary['results'])} trained policies)"
        )
        return
    if args.iteration_evaluation is None or not args.training_dir:
        parser.error(
            "provide --checkpoint-dir, or both --training-dir and "
            "--iteration-evaluation"
        )
    if args.training_through_testing:
        parser.error("--training-through-testing requires --checkpoint-dir")
    if args.morphology_seed is not None:
        parser.error("--morphology-seed requires --checkpoint-dir")
    if args.experimental_flat_foot_biped or args.experimental_ankle_biped:
        parser.error("experimental biped models require --checkpoint-dir")
    if args.require_regular_walking:
        parser.error("--require-regular-walking requires --checkpoint-dir")
    evaluation = _read_json(args.iteration_evaluation)
    evaluation["_source_path"] = str(args.iteration_evaluation.resolve())
    histories, traces, _, _ = _validate_sources(args.training_dir, evaluation)
    animation = make_animation(
        histories,
        traces,
        evaluation,
        fps=args.fps,
        width=args.width,
        height=args.height,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    animation.save(args.output, writer=PillowWriter(fps=args.fps), dpi=72)
    for renderer in animation._renderers_to_close.values():
        renderer.close()
    plt.close(animation._figure_to_close)
    print(f"Iteration animation saved: {args.output}")


if __name__ == "__main__":
    main()
