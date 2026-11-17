from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

from .controllers import (
    LEGACY_CPG_TIMING,
    REFERENCE_CPG_TIMING,
    VISION_CONTACT_PROTOCOL,
    CPG_RBFN,
    CTRNN,
    CoupledCTRNN,
    Observation,
)
from .biped_controller import ModelBasedBipedController
from .experiment import (
    _apply_postural_reflex,
    _apply_shared_sensory_feedback,
    _ankle_balance_targets,
    _biped_support_gate,
    _joint_addresses,
    BIPED_BALANCE_PROTOCOL,
    _foot_ground_clearances,
    _maximum_unsupported_foot_clearance,
    _foot_ground_contacts,
    _foot_ground_slip,
    _visual_terrain_proximity,
    gait_metrics,
    posture_metrics,
    run_episode,
)
from .generate import generate_morphology, make_generated_model, make_terrain_xml, sample_morphology
from .hexapod_controller import HexapodWalkingCPG, HexapodWalkingCTRNN, HexapodWalkingCTRNNCPG
from .quadruped_controller import QuadrupedWalkingCPG, QuadrupedWalkingCTRNN, QuadrupedWalkingCTRNNCPG
from .morphology import (
    biped_adapter,
    make_articulated_ankle_biped,
    make_flat_foot_standing_biped,
    make_biped_model,
    hexapod_adapter,
    make_quadruped_model,
    make_walking_quadruped,
    quadruped_adapter,
)
from .training import (
    load_controller_checkpoint,
    locomotion_objective,
    train_controller,
)
from .world import JOINT_NAMES, make_hexapod_model


ROOT = Path(__file__).resolve().parents[2]
POLICY = ROOT / "CPG-RBFN-framework" / "data" / "RL_job_base.json"


def observation() -> Observation:
    return Observation(
        joint_position=np.zeros((6, 3)),
        joint_velocity=np.zeros((6, 3)),
        roll_pitch=np.zeros(2),
        body_velocity=np.zeros(3),
        angular_velocity=np.zeros(3),
        foot_contact=np.zeros(6, dtype=bool),
        foot_contact_force=np.zeros(6),
        terrain_ahead=0.0,
    )


class NeuromechanicsSmokeTests(unittest.TestCase):
    def test_training_resume_preserves_optimizer_state(self) -> None:
        def interrupt_after_first_iteration(row):
            if row["iteration"] == 1:
                raise RuntimeError("interrupted")

        with tempfile.TemporaryDirectory() as output_dir:
            root = Path(output_dir)
            settings = dict(
                iterations=2, population=2, duration=0.02, seed=13,
                diagonal_vision=True, reference_cpg_timing=True,
            )
            baseline = train_controller(
                "cpg-rbfn", CPG_RBFN(POLICY), make_hexapod_model(), hexapod_adapter(),
                root / "complete.json", **settings,
            )
            path = root / "resumed.json"
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                train_controller(
                    "cpg-rbfn", CPG_RBFN(POLICY), make_hexapod_model(), hexapod_adapter(),
                    path, on_iteration=interrupt_after_first_iteration, **settings,
                )
            self.assertTrue(path.with_suffix(".progress.json").is_file())
            resumed = train_controller(
                "cpg-rbfn", CPG_RBFN(POLICY), make_hexapod_model(), hexapod_adapter(),
                path, resume=True, **settings,
            )
            self.assertEqual(resumed["parameters"], baseline["parameters"])
            self.assertEqual(resumed["training"]["history"], baseline["training"]["history"])
            with self.assertRaisesRegex(ValueError, "configuration does not match"):
                train_controller(
                    "cpg-rbfn", CPG_RBFN(POLICY), make_hexapod_model(), hexapod_adapter(),
                    path, resume=True, **{**settings, "population": 3},
                )

    def test_reference_cpg_timing_is_independent_of_control_timestep(self) -> None:
        controllers = [CPG_RBFN(POLICY), CPG_RBFN(POLICY)]
        for controller, dt in zip(controllers, (0.002, 0.01)):
            controller.timing_protocol = REFERENCE_CPG_TIMING
            controller.reset()
            for _ in range(round(1.0 / dt)):
                controller.step(observation(), dt)
        np.testing.assert_allclose(controllers[0].oscillator, controllers[1].oscillator, atol=1e-12)
        np.testing.assert_allclose(controllers[0].last_target, controllers[1].last_target, atol=1e-12)
        self.assertEqual(controllers[0].history_index, controllers[1].history_index)

    def test_checkpoint_roundtrip_preserves_reference_cpg_timing(self) -> None:
        with tempfile.TemporaryDirectory() as output_dir:
            path = Path(output_dir) / "controller.json"
            controller = CPG_RBFN(POLICY)
            train_controller(
                "cpg-rbfn", controller, make_hexapod_model(), hexapod_adapter(), path,
                iterations=1, population=2, duration=0.02, reference_cpg_timing=True,
            )
            restored = CPG_RBFN(POLICY)
            self.assertEqual(restored.timing_protocol, LEGACY_CPG_TIMING)
            load_controller_checkpoint("cpg-rbfn", restored, path)
            self.assertEqual(restored.timing_protocol, REFERENCE_CPG_TIMING)

    def test_long_training_replays_include_first_and_last_iterations(self) -> None:
        from .animate import _training_replay_indices

        self.assertEqual(_training_replay_indices(9, 9), list(range(9)))
        self.assertEqual(_training_replay_indices(65, 9), list(range(0, 65, 8)))
        with self.assertRaises(ValueError):
            _training_replay_indices(65, 1)

    def test_regular_walking_gate_requires_steady_forward_steps_without_falls(self) -> None:
        from .animate import _regular_walking_failures

        valid = {
            "locomotion_constraints_satisfied": True,
            "posture_failure_fraction": 0.0,
            "straightness_constraint_satisfied": True,
            "foot_clearance_constraint_satisfied": True,
            "maximum_swing_foot_clearance_m": [0.02, 0.02],
            "minimum_swing_foot_clearance_m": 0.01,
            "ground_touchdowns_per_foot": [2, 2],
            "ground_liftoffs_per_foot": [2, 2],
            "window_forward_speed_m_s": [0.0, 0.2, 0.2],
            "characteristic_leg_length_m": 0.5,
        }
        self.assertEqual(_regular_walking_failures(valid), [])
        for update in (
            {"locomotion_constraints_satisfied": False},
            {"posture_failure_fraction": 0.01},
            {"straightness_constraint_satisfied": False},
            {"foot_clearance_constraint_satisfied": False},
            {"ground_touchdowns_per_foot": [2, 1]},
            {"window_forward_speed_m_s": [0.0, 0.2, -0.2]},
            {"window_forward_speed_m_s": [0.0]},
            {"supported_ground_touchdowns_per_foot": [0, 0]},
            {"supported_window_forward_speed_m_s": [0.0, 0.0, 0.0]},
            {"supported_foot_clearance_constraint_satisfied": False},
        ):
            with self.subTest(update=update):
                self.assertTrue(_regular_walking_failures({**valid, **update}))

    def test_generated_morphologies_preserve_bilateral_symmetry_in_motion(self) -> None:
        pairs = {
            "hexapod": ((0, 3), (1, 4), (2, 5)),
            "quadruped": ((0, 1), (2, 3)),
            "biped": ((0, 1),),
        }
        for morphology, leg_pairs in pairs.items():
            for seed in (1, 42):
                with self.subTest(morphology=morphology, seed=seed):
                    model, adapter = make_generated_model(morphology, seed, terrain="flat")
                    data = mujoco.MjData(model)
                    mujoco.mj_resetDataKeyframe(model, data, 0)
                    for left, right in leg_pairs:
                        for joint, offset in enumerate((0.1, 0.07, -0.04)):
                            for leg, sign in ((left, 1), (right, -1 if joint == 0 else 1)):
                                joint_id = mujoco.mj_name2id(
                                    model, mujoco.mjtObj.mjOBJ_JOINT,
                                    adapter.leg_joint_names[leg][joint],
                                )
                                data.qpos[model.jnt_qposadr[joint_id]] += sign * offset
                    mujoco.mj_forward(model, data)
                    for left, right in leg_pairs:
                        ids = [
                            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, adapter.foot_geom_names[leg][0])
                            for leg in (left, right)
                        ]
                        np.testing.assert_allclose(
                            data.geom_xpos[ids[0]], data.geom_xpos[ids[1]] * [1, -1, 1], atol=1e-10,
                        )
                        np.testing.assert_allclose(model.geom_size[ids[0]], model.geom_size[ids[1]])
                        bodies = [int(model.geom_bodyid[geom_id]) for geom_id in ids]
                        for _ in range(3):
                            self.assertAlmostEqual(model.body_mass[bodies[0]], model.body_mass[bodies[1]])
                            np.testing.assert_allclose(model.body_inertia[bodies[0]], model.body_inertia[bodies[1]])
                            bodies = [int(model.body_parentid[body]) for body in bodies]
                        for name_left, name_right in zip(adapter.leg_joint_names[left], adapter.leg_joint_names[right]):
                            joint_left = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name_left)
                            joint_right = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name_right)
                            np.testing.assert_allclose(model.jnt_range[joint_left], model.jnt_range[joint_right])
                        for name_left, name_right in zip(adapter.actuator_names[left], adapter.actuator_names[right]):
                            actuator_left = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name_left)
                            actuator_right = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name_right)
                            np.testing.assert_allclose(model.actuator_gainprm[actuator_left], model.actuator_gainprm[actuator_right])
                            np.testing.assert_allclose(model.actuator_forcerange[actuator_left], model.actuator_forcerange[actuator_right])

    def test_generated_morphology_is_reproducible_and_versioned_by_parameters(self) -> None:
        variation = sample_morphology("quadruped", 42)
        first, adapter = generate_morphology(variation, terrain="randomized", terrain_seed=11)
        second, same_adapter = generate_morphology(variation, terrain="randomized", terrain_seed=11)
        changed, changed_adapter = generate_morphology(
            replace(variation, size_scale=variation.size_scale * 1.01),
            terrain="randomized", terrain_seed=11,
        )
        self.assertEqual(first, second)
        self.assertEqual(adapter.model_version, same_adapter.model_version)
        self.assertNotEqual(first, changed)
        self.assertNotEqual(adapter.model_version, changed_adapter.model_version)
        model = mujoco.MjModel.from_xml_string(first)
        metrics = run_episode(model, CTRNN(), duration=0.1, morphology=adapter, terrain="randomized")
        self.assertTrue(np.isfinite(metrics["distance_x_m"]))
        with self.assertRaises(ValueError):
            generate_morphology(replace(variation, paired_leg_scales=(1.0,)))
        with self.assertRaises(ValueError):
            generate_morphology(replace(variation, density_scale=float("nan")))

    def test_generated_models_work_with_each_controller_and_sensory_protocol(self) -> None:
        for morphology in ("hexapod", "quadruped", "biped"):
            model, adapter = make_generated_model(morphology, 12, terrain="randomized", terrain_seed=11)
            for factory in (lambda: CPG_RBFN(POLICY), CTRNN, CoupledCTRNN):
                controller = factory()
                controller.sensory_protocol = VISION_CONTACT_PROTOCOL
                with self.subTest(morphology=morphology, controller=type(controller).__name__):
                    metrics = run_episode(
                        model, controller, duration=0.02, morphology=adapter, terrain="randomized",
                    )
                    self.assertTrue(np.isfinite(metrics["distance_x_m"]))

    def test_terrain_creator_seed_and_scale(self) -> None:
        for terrain in ("randomized", "randomized_steps"):
            with self.subTest(terrain=terrain):
                first = make_terrain_xml(terrain, 11, 0.34)
                self.assertEqual(first, make_terrain_xml(terrain, 11, 0.34))
                self.assertNotEqual(first, make_terrain_xml(terrain, 23, 0.34))
                self.assertNotEqual(first, make_terrain_xml(terrain, 11, 0.5))
                model = mujoco.MjModel.from_xml_string(first)
                self.assertGreater(model.ngeom, 1)
        with self.assertRaises(ValueError):
            make_terrain_xml("randomized", 0, 0.0)

    def test_generated_morphology_training_and_evaluation_cli(self) -> None:
        with tempfile.TemporaryDirectory() as output_dir:
            checkpoint_dir = Path(output_dir) / "checkpoints"
            evaluation = Path(output_dir) / "evaluation.json"
            common = ["--morphology", "quadruped", "--controller", "ctrnn", "--morphology-seed", "42"]
            subprocess.run(
                [
                    sys.executable, "-m", "neuromechanics.train", *common,
                    "--iterations", "1", "--population", "2", "--duration", "0.02",
                    "--training-terrains", "randomized", "--training-terrain-seeds", "11",
                    "--output-dir", str(checkpoint_dir),
                ],
                check=True, capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1],
            )
            subprocess.run(
                [
                    sys.executable, "-m", "neuromechanics.evaluate", *common,
                    "--terrain", "randomized", "--seed", "23", "--duration", "0.02",
                    "--training-dir", str(checkpoint_dir), "--output", str(evaluation),
                ],
                check=True, capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1],
            )
            self.assertTrue(evaluation.is_file())
            wrong_seed = subprocess.run(
                [
                    sys.executable, "-m", "neuromechanics.evaluate",
                    "--morphology", "quadruped", "--controller", "ctrnn",
                    "--morphology-seed", "43", "--terrain", "randomized",
                    "--seed", "23", "--duration", "0.02",
                    "--training-dir", str(checkpoint_dir), "--output", str(evaluation),
                ],
                capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1],
            )
            self.assertNotEqual(wrong_seed.returncode, 0)
            self.assertIn("morphology model", wrong_seed.stderr.lower())

    def test_animation_replay_rejects_mismatched_training_outcomes(self) -> None:
        from .animate import _validate_replay_metrics

        saved = {"distance_x_m": 0.2, "fell": False}
        _validate_replay_metrics({"distance_x_m": 0.2, "fell": False}, saved, "pair")
        for replay in (
            {"distance_x_m": 0.3, "fell": False},
            {"distance_x_m": 0.2, "fell": True},
        ):
            with self.subTest(replay=replay), self.assertRaises(ValueError):
                _validate_replay_metrics(replay, saved, "pair")

    def test_diagonal_gait_requires_contact_cycles_not_stationary_pose(self) -> None:
        diagonal = np.array([[1, 0, 0, 1], [0, 1, 1, 0]] * 3, dtype=bool)
        gait = gait_metrics(diagonal, "quadruped", 0.05)
        self.assertTrue(gait["gait_constraint_satisfied"])
        self.assertEqual(gait["gait_coordination_fraction"], 1.0)
        static = gait_metrics(np.tile(diagonal[0], (6, 1)), "quadruped", 0.05)
        self.assertFalse(static["gait_constraint_satisfied"])
        self.assertEqual(static["gait_coordination_fraction"], 1.0)
        lateral = np.array([[1, 0, 1, 0], [0, 1, 0, 1]] * 3, dtype=bool)
        self.assertFalse(gait_metrics(lateral, "quadruped", 0.05)["gait_constraint_satisfied"])

    def test_foot_terrain_contact_excludes_body_contacts(self) -> None:
        model = make_biped_model(terrain="flat")
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        ground_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
        feet = tuple(
            {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)}
            for name in ("footR", "footL")
        )
        self.assertTrue(np.all(_foot_ground_contacts(data, feet, {ground_id})))
        torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "torso_geom")
        self.assertFalse(np.any(_foot_ground_contacts(data, ({torso_id},), {ground_id})))

    def test_visual_rays_and_shared_sensory_feedback(self) -> None:
        model = make_hexapod_model(terrain="randomized", seed=11)
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        model.geom_group[model.geom_bodyid == 0] = 2
        nearby = _visual_terrain_proximity(model, data, 0, 0.26)
        data.qpos[2] += 2.0
        mujoco.mj_forward(model, data)
        distant = _visual_terrain_proximity(model, data, 0, 0.26)
        self.assertGreater(nearby, distant)
        sensed = observation()
        sensed.foot_contact[0] = True
        sensed.foot_contact_force[0] = 3.0
        sensed = replace(sensed, terrain_ahead=0.5)
        target = np.zeros((6, 3))
        _apply_shared_sensory_feedback(target, sensed, hexapod_adapter())
        self.assertLess(target[0, 2], 0.0)
        self.assertGreater(target[1, 2], 0.0)

    def test_clearance_rays_measure_actual_height_above_ground(self) -> None:
        model = make_biped_model(terrain="flat")
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        model.geom_group[model.geom_bodyid == 0] = 2
        feet = tuple(
            {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)}
            for name in ("footR", "footL")
        )
        initial = _foot_ground_clearances(model, data, feet, 0.5)
        data.qpos[2] += 0.04
        mujoco.mj_forward(model, data)
        lifted = _foot_ground_clearances(model, data, feet, 0.5)
        np.testing.assert_allclose(lifted - initial, 0.04, atol=0.001)
        clearances = np.array([[0.01, 0.02], [0.5, 0.5], [0.03, 0.04]])
        contacts = np.array([[False, True], [False, False], [True, False]])
        np.testing.assert_allclose(
            _maximum_unsupported_foot_clearance(
                clearances, contacts, np.array([False, True, False]),
            ),
            [0.01, 0.04],
        )
        tile_model = make_hexapod_model(terrain="randomized", seed=11)
        tile_data = mujoco.MjData(tile_model)
        mujoco.mj_forward(tile_model, tile_data)
        tile_model.geom_group[tile_model.geom_bodyid == 0] = 2
        tile_id = next(
            i for i in range(tile_model.ngeom)
            if (mujoco.mj_id2name(tile_model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("rough_")
        )
        foot_id = mujoco.mj_name2id(tile_model, mujoco.mjtObj.mjOBJ_GEOM, "foot0")
        tile_data.geom_xpos[foot_id] = (
            tile_model.geom_pos[tile_id]
            + [0.0, 0.0, tile_model.geom_size[tile_id, 2] + tile_model.geom_size[foot_id, 0] + 0.04]
        )
        np.testing.assert_allclose(
            _foot_ground_clearances(tile_model, tile_data, ({foot_id},), 0.26),
            [0.04], atol=1e-5,
        )

    def test_checkpoint_roundtrip_preserves_shared_sensory_protocol(self) -> None:
        controller = CTRNN()
        with tempfile.TemporaryDirectory() as output_dir:
            path = Path(output_dir) / "controller.json"
            checkpoint = train_controller(
                "ctrnn", controller, make_hexapod_model(), hexapod_adapter(), path,
                iterations=1, population=2, duration=0.02, diagonal_vision=True,
            )
            self.assertEqual(checkpoint["training"]["sensory_protocol"], VISION_CONTACT_PROTOCOL)
            restored = CTRNN()
            load_controller_checkpoint(
                "ctrnn", restored, path,
                morphology_name="hexapod", morphology_model=hexapod_adapter().model_version,
            )
            self.assertEqual(restored.sensory_protocol, VISION_CONTACT_PROTOCOL)

    def test_shared_sensory_protocol_changes_actions_for_all_controllers(self) -> None:
        factories = (lambda: CPG_RBFN(POLICY), CTRNN, CoupledCTRNN)
        with tempfile.TemporaryDirectory() as output_dir:
            for factory in factories:
                traces = []
                for protocol in ("legacy", VISION_CONTACT_PROTOCOL):
                    controller = factory()
                    controller.sensory_protocol = protocol
                    output = Path(output_dir) / f"{type(controller).__name__}_{protocol}"
                    run_episode(
                        make_quadruped_model(terrain="randomized", seed=11),
                        controller, duration=0.1, controller_dt=0.002,
                        terrain="randomized", output=output, morphology=quadruped_adapter(),
                    )
                    with np.load(output.with_suffix(".npz")) as trace:
                        traces.append(trace["joint_position_target"].copy())
                with self.subTest(controller=type(controller).__name__):
                    self.assertFalse(np.allclose(traces[0], traces[1]))

    def test_hexapod_has_floating_base_and_18_position_actuators(self) -> None:
        model = make_hexapod_model()
        self.assertEqual(model.nq, 25)
        self.assertEqual(model.nv, 24)
        self.assertEqual(model.nu, 18)
        self.assertEqual(len(JOINT_NAMES), 18)
        self.assertEqual(model.opt.timestep, 0.001)

    def test_custom_quadruped_has_four_generated_actuated_legs(self) -> None:
        model = make_quadruped_model()
        self.assertEqual(model.nq, 19)
        self.assertEqual(model.nv, 18)
        self.assertEqual(model.nu, 12)
        self.assertEqual(model.nmesh, 0)
        self.assertAlmostEqual(float(model.body_mass.sum()), 4.32, places=6)
        self.assertEqual(quadruped_adapter().model_version, "custom-quadruped-v1")
        metrics = run_episode(
            model,
            CPG_RBFN(POLICY),
            duration=0.2,
            controller_dt=0.002,
            morphology=quadruped_adapter(),
        )
        self.assertFalse(metrics["fell"])
        self.assertGreater(metrics["mean_number_of_contacts"], 0.0)

    def test_biped_initial_pose_does_not_penetrate_the_ground(self) -> None:
        model = make_biped_model(terrain="flat")
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        foot_geom_ids = {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("footR", "footL")
        }
        ground_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "ground"
        )
        self.assertAlmostEqual(
            float(data.qpos[2]),
            float(biped_adapter().initial_root_position[2]),
        )
        self.assertGreater(data.ncon, 0)
        for index in range(data.ncon):
            contact = data.contact[index]
            contact_geoms = {int(contact.geom1), int(contact.geom2)}
            self.assertIn(ground_id, contact_geoms)
            self.assertEqual(len(contact_geoms & foot_geom_ids), 1)
            self.assertGreaterEqual(float(contact.dist), -0.002)

    def test_biped_has_hip_flexion_and_knee_flexion_at_anatomical_joints(self) -> None:
        model = make_biped_model(terrain="flat")
        for joint_name, expected_body in (
            ("R_HAA", "hipR"),
            ("R_HFE", "hipR"),
            ("R_KFE", "kneeR"),
        ):
            joint_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
            )
            body_id = int(model.jnt_bodyid[joint_id])
            self.assertEqual(
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id),
                expected_body,
            )

    def test_flat_foot_biped_stands_without_nonfoot_support(self) -> None:
        class StandingController:
            def __init__(self, adapter):
                self.adapter = adapter

            def reset(self) -> None:
                pass

            def step(self, current_observation, dt: float) -> np.ndarray:
                del current_observation, dt
                return np.tile(self.adapter.controller_reference, (6, 1))

        original_adapter = biped_adapter()
        original = run_episode(
            make_biped_model(terrain="flat"), StandingController(original_adapter),
            duration=6.0, controller_dt=0.002, morphology=original_adapter,
        )
        self.assertGreater(original["nonfoot_ground_contact_fraction"], 0.01)

        model, adapter = make_flat_foot_standing_biped()
        metrics = run_episode(
            model, StandingController(adapter),
            duration=6.0, controller_dt=0.002, morphology=adapter,
        )
        self.assertFalse(metrics["fell"])
        self.assertLessEqual(metrics["nonfoot_ground_contact_fraction"], 0.01)
        self.assertFalse(metrics["nonfoot_support_failure"])
        self.assertGreater(metrics["upright_fraction"], 0.95)
        controller = CTRNN()
        controller.sensory_protocol = VISION_CONTACT_PROTOCOL
        metrics = run_episode(model, controller, duration=0.1, morphology=adapter)
        self.assertEqual(len(metrics["maximum_swing_foot_clearance_m"]), 2)

    def test_articulated_ankle_biped_stands_and_records_balance_feedback(self) -> None:
        class StandingController:
            def __init__(self, adapter):
                self.adapter = adapter

            def reset(self) -> None:
                pass

            def step(self, current_observation, dt: float) -> np.ndarray:
                del current_observation, dt
                return np.tile(self.adapter.controller_reference, (6, 1))

        model, adapter = make_articulated_ankle_biped()
        self.assertEqual((model.nq, model.nv, model.nu), (17, 16, 10))
        self.assertEqual(
            adapter.model_version,
            "experimental-flat-foot-articulated-ankle-biped-v2",
        )
        self.assertEqual(len(adapter.ankle_actuator_names), 2)
        metrics = run_episode(
            model, StandingController(adapter), duration=6.0,
            controller_dt=0.002, morphology=adapter,
        )
        self.assertFalse(metrics["fell"])
        self.assertLessEqual(metrics["nonfoot_ground_contact_fraction"], 0.01)
        self.assertEqual(
            metrics["ankle_balance_protocol"],
            "contact-gated-trunk-angle-rate-v2",
        )

    def test_ankle_balance_targets_use_trunk_feedback_only_in_stance(self) -> None:
        _, adapter = make_articulated_ankle_biped()
        sensed = replace(
            observation(),
            roll_pitch=np.array([0.1, -0.2]),
            angular_velocity=np.array([0.05, -0.1, 0.0]),
            foot_contact=np.array([True, False, False, False, False, False]),
        )
        targets = _ankle_balance_targets(sensed, adapter)
        self.assertLess(targets[0, 0], 0.0)
        self.assertLess(targets[0, 1], 0.0)
        np.testing.assert_array_equal(targets[1], np.zeros(2))

    def test_model_based_controller_shifts_roll_reference_before_swing(self) -> None:
        _, adapter = make_articulated_ankle_biped()
        controller = ModelBasedBipedController(adapter)
        feet = np.zeros((6, 3), dtype=float)
        feet[0] = [0.025, 0.085, 0.018]
        feet[1] = [0.025, -0.085, 0.018]
        sensed = replace(
            observation(),
            foot_contact=np.array([True, True, False, False, False, False]),
            root_position=np.array([0.0, 0.0, 0.59]),
            root_rotation=np.eye(3),
            foot_position=feet,
        )

        controller.step(sensed, 0.08)
        self.assertAlmostEqual(controller.ankle_roll_reference_rad, -0.07)
        controller.step(sensed, 0.08)
        self.assertAlmostEqual(controller.ankle_roll_reference_rad, -0.14)

    def test_ankle_biped_training_cli_records_versioned_model(self) -> None:
        with tempfile.TemporaryDirectory() as output_dir:
            subprocess.run(
                [
                    sys.executable, "-m", "neuromechanics.train",
                    "--morphology", "biped", "--controller", "ctrnn",
                    "--experimental-ankle-biped", "--iterations", "1",
                    "--population", "2", "--duration", "0.02",
                    "--training-terrains", "randomized",
                    "--training-terrain-seeds", "11",
                    "--output-dir", output_dir,
                ],
                check=True, capture_output=True, text=True,
                cwd=Path(__file__).resolve().parents[1],
            )
            checkpoint = json.loads(
                (
                    Path(output_dir) / "biped" / "ctrnn_1iter.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(
                checkpoint["morphology_model"],
                "experimental-flat-foot-articulated-ankle-biped-v2",
            )
            self.assertEqual(
                checkpoint["training"]["ankle_balance_protocol"],
                "contact-gated-trunk-angle-rate-v2",
            )
            self.assertEqual(
                checkpoint["training"]["ankle_balance_reflex_gains"],
                {"roll": [0.35, 0.08], "pitch": [0.65, 0.12]},
            )
            self.assertEqual(
                checkpoint["training"]["ankle_actuator_model"],
                {"kp_Nm_per_rad": 18.0, "kv_Nm_s_per_rad": 0.8, "force_limit_Nm": 3.0},
            )

    def test_biped_support_gate_delays_unsafe_lift_but_allows_supported_lift(self) -> None:
        model, adapter = make_flat_foot_standing_biped()
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        qpos, _ = _joint_addresses(model, adapter)
        feet = tuple(
            {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, names[0])}
            for names in adapter.foot_geom_names
        )
        ground = set(np.flatnonzero(model.geom_bodyid == 0))
        root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, adapter.root_joint_name)
        root_body = int(model.jnt_bodyid[root])
        scratch = mujoco.MjData(model)
        for leg in range(2):
            with self.subTest(leg=leg):
                desired = data.qpos[qpos].copy()
                desired[leg, 1:] = [-0.2, 0.4]
                target = desired.copy()
                blocked = _biped_support_gate(
                    model, data, adapter, target, qpos, feet, ground, root_body, scratch,
                )
                self.assertEqual(blocked.tolist(), [leg == 0, leg == 1])
                self.assertLess(target[leg, 2], desired[leg, 2])
                self.assertGreater(target[leg, 2], 0)
                self.assertGreater(target[0, 0] if leg == 0 else -target[0, 0], 0)

                foot_id = next(iter(feet[1 - leg]))
                center = data.subtree_com[root_body].copy()
                sole = data.geom_xpos[foot_id] - [0, 0, model.geom_size[foot_id, 2]]
                data.qvel[:2] = (sole[:2] - center[:2]) / np.sqrt((center[2] - sole[2]) / 9.81)
                mujoco.mj_forward(model, data)
                target = desired.copy()
                blocked = _biped_support_gate(
                    model, data, adapter, target, qpos, feet, ground, root_body, scratch,
                )
                self.assertFalse(np.any(blocked))
                np.testing.assert_allclose(target, desired)
                data.qvel[:] = 0
                mujoco.mj_forward(model, data)

        data.qpos[qpos[1, 1:]] = [-0.5, 1.0]
        mujoco.mj_forward(model, data)
        self.assertFalse(_foot_ground_contacts(data, feet, ground)[1])
        desired = data.qpos[qpos].copy()
        desired[1, 2] += 0.2
        desired[0, 1:] = [-0.2, 0.4]
        target = desired.copy()
        blocked = _biped_support_gate(
            model, data, adapter, target, qpos, feet, ground, root_body, scratch,
        )
        self.assertTrue(blocked[0])
        self.assertFalse(blocked[1])

    def test_box_foot_clearance_accounts_for_terrain_at_foot_edge(self) -> None:
        model = mujoco.MjModel.from_xml_string("""
            <mujoco>
              <worldbody>
                <geom name="ground" type="plane" size="1 1 0.1" group="2"/>
                <geom name="step" type="box" pos="0.12 0 0.05" size="0.05 0.2 0.05" group="2"/>
                <body pos="0 0 0.08">
                  <freejoint/>
                  <geom name="foot" type="box" size="0.05 0.03 0.02" mass="0.1"/>
                </body>
              </worldbody>
            </mujoco>
        """)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        foot = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "foot")
        clearance = _foot_ground_clearances(model, data, ({foot},), 0.5)
        np.testing.assert_allclose(clearance, [0.02], atol=1e-6)
        data.qpos[0] = -0.5
        data.qpos[2] = 0.06
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(
            _foot_ground_clearances(model, data, ({foot},), 0.5), [0.04], atol=1e-6,
        )
        data.qpos[2] = 0.04 + 0.05 * np.sin(np.pi / 6) + 0.02 * np.cos(np.pi / 6)
        data.qpos[3:7] = [np.cos(np.pi / 12), 0, np.sin(np.pi / 12), 0]
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(
            _foot_ground_clearances(model, data, ({foot},), 0.5), [0.04], atol=1e-6,
        )

    def test_experimental_biped_training_evaluation_and_model_compatibility(self) -> None:
        from .animate import _build_morphology

        with tempfile.TemporaryDirectory() as output_dir:
            checkpoint_dir = Path(output_dir) / "checkpoints"
            evaluation = Path(output_dir) / "evaluation.json"
            common = ["--morphology", "biped", "--controller", "all", "--experimental-flat-foot-biped"]
            subprocess.run(
                [
                    sys.executable, "-m", "neuromechanics.train", *common,
                    "--diagonal-vision", "--supported-walking-objective",
                    "--biped-balance",
                    "--iterations", "1", "--population", "2",
                    "--duration", "0.02", "--training-terrains", "randomized",
                    "--training-terrain-seeds", "11", "--output-dir", str(checkpoint_dir),
                ],
                check=True, capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1],
            )
            subprocess.run(
                [
                    sys.executable, "-m", "neuromechanics.evaluate", *common,
                    "--terrain", "randomized", "--seed", "23", "--duration", "0.02",
                    "--training-dir", str(checkpoint_dir), "--output", str(evaluation),
                ],
                check=True, capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1],
            )
            rows = json.loads(evaluation.read_text())["results"]
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(
                row["morphology_model"] == "experimental-flat-foot-standing-biped-v1"
                for row in rows
            ))
            self.assertTrue(all(
                "supported_gait_constraint_satisfied" in row["trained"] for row in rows
            ))
            self.assertTrue(all(
                row["trained"]["balance_protocol"] == BIPED_BALANCE_PROTOCOL
                and row["baseline"]["balance_protocol"] == BIPED_BALANCE_PROTOCOL
                for row in rows
            ))
            self.assertTrue(all(
                json.loads((checkpoint_dir / "biped" / f"{name}_1iter.json").read_text())
                ["training"]["objective_version"] == "supported-walking-v3"
                for name in ("cpg-rbfn", "ctrnn-cpg", "ctrnn")
            ))
            incompatible = subprocess.run(
                [
                    sys.executable, "-m", "neuromechanics.train", *common,
                    "--diagonal-vision", "--resume", "--iterations", "1",
                    "--population", "2", "--duration", "0.02",
                    "--training-terrains", "randomized", "--training-terrain-seeds", "11",
                    "--output-dir", str(checkpoint_dir),
                ],
                capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1],
            )
            self.assertNotEqual(incompatible.returncode, 0)
            self.assertIn("configuration does not match", incompatible.stderr)
            _, animation_adapter = _build_morphology(
                "biped", "randomized", 23, experimental_flat_foot_biped=True,
            )
            self.assertEqual(animation_adapter.model_version, rows[0]["morphology_model"])
            run_output = Path(output_dir) / "run"
            subprocess.run(
                [
                    sys.executable, "-m", "neuromechanics.run",
                    "--morphology", "biped", "--controller", "ctrnn",
                    "--experimental-flat-foot-biped", "--duration", "0.02",
                    "--output", str(run_output),
                ],
                check=True, capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1],
            )
            run_metrics = json.loads(run_output.with_suffix(".json").read_text())
            self.assertEqual(run_metrics["morphology_model"], animation_adapter.model_version)
            mismatch = subprocess.run(
                [
                    sys.executable, "-m", "neuromechanics.evaluate",
                    "--morphology", "biped", "--controller", "ctrnn",
                    "--duration", "0.02", "--training-dir", str(checkpoint_dir),
                    "--output", str(evaluation),
                ],
                capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1],
            )
            self.assertNotEqual(mismatch.returncode, 0)
            self.assertIn("does not match requested", mismatch.stderr)

    def test_quadruped_postural_reflex_maps_pitch_and_roll_to_limb_groups(self) -> None:
        sensed = observation()
        sensed.roll_pitch[:] = (0.2, 0.3)
        sensed.angular_velocity[:] = (0.4, 0.5, 0.0)
        target = np.zeros((6, 3))
        _apply_postural_reflex(target, sensed, quadruped_adapter())
        np.testing.assert_allclose(
            target[[0, 3, 5, 2], 1],
            [0.35, 0.35, -0.35, -0.35],
        )
        np.testing.assert_allclose(
            target[[0, 3, 5, 2], 0],
            [-0.24, 0.24, -0.24, 0.24],
        )
        np.testing.assert_allclose(target[:, 2], np.zeros(6))

    def test_reference_policy_outputs_finite_limited_shape(self) -> None:
        controller = CPG_RBFN(POLICY)
        target = controller.step(observation(), 0.002)
        self.assertEqual(target.shape, (6, 3))
        self.assertTrue(np.all(np.isfinite(target)))

    def test_ctrnn_variants_output_finite_targets(self) -> None:
        for controller in (CTRNN(), CoupledCTRNN()):
            target = controller.step(observation(), 0.002)
            self.assertEqual(target.shape, (6, 3))
            self.assertTrue(np.all(np.isfinite(target)))

    def test_ctrnn_sensory_feedback_changes_neural_state(self) -> None:
        controller = CTRNN()
        initial = controller.state.copy()
        sensed = Observation(
            joint_position=np.zeros((6, 3)),
            joint_velocity=np.zeros((6, 3)),
            roll_pitch=np.array([0.2, -0.1]),
            body_velocity=np.zeros(3),
            angular_velocity=np.zeros(3),
            foot_contact=np.array([True, False, True, False, True, False]),
            foot_contact_force=np.array([4.0, 0.0, 3.0, 0.0, 2.0, 0.0]),
            terrain_ahead=0.0,
        )
        controller.step(sensed, 0.002)
        self.assertFalse(np.array_equal(initial, controller.state))

    def test_posture_failure_counts_as_fall_even_above_height_threshold(self) -> None:
        height = np.full(100, 0.3)
        tipped = np.full(100, np.deg2rad(70.0))
        posture = posture_metrics(height, tipped, np.zeros(100))
        self.assertTrue(posture["fell"])
        self.assertEqual(posture["upright_fraction"], 0.0)
        exactly_five_percent = np.zeros(100)
        exactly_five_percent[:5] = np.deg2rad(70.0)
        self.assertFalse(
            posture_metrics(height, exactly_five_percent, np.zeros(100))["fell"]
        )
        six_percent = exactly_five_percent.copy()
        six_percent[5] = np.deg2rad(70.0)
        self.assertTrue(posture_metrics(height, six_percent, np.zeros(100))["fell"])

    def test_locomotion_objective_rewards_straight_upright_motion(self) -> None:
        metrics = {
            "distance_x_m": 1.0,
            "distance_y_m": 0.0,
            "window_forward_speed_m_s": [0.2, 0.2, 0.2, 0.2],
            "lateral_displacement_per_leg_length": 0.0,
            "lateral_deviation_rms_per_leg_length": 0.0,
            "heading_error_rms_rad": 0.0,
            "characteristic_leg_length_m": 0.5,
            "roll_rms_rad": 0.0,
            "pitch_rms_rad": 0.0,
            "fell": False,
            "posture_failure_fraction": 0.0,
            "normalized_minimum_height_deficit": 0.0,
            "dimensionless_actuator_torque_rms": 0.0,
            "actuator_force_saturation_fraction": 0.0,
        }
        straight_score = locomotion_objective(metrics)
        stopped_score = locomotion_objective(
            dict(metrics, window_forward_speed_m_s=[0.0] * 4)
        )
        overspeed_score = locomotion_objective(
            dict(metrics, window_forward_speed_m_s=[0.4] * 4)
        )
        sideways = dict(
            metrics,
            distance_y_m=0.0,
            lateral_deviation_rms_per_leg_length=2.0,
        )
        tipped = dict(metrics, fell=True)
        unstable = dict(metrics, posture_failure_fraction=0.1)
        self.assertGreater(straight_score, stopped_score)
        self.assertGreater(straight_score, overspeed_score)
        self.assertGreater(straight_score, locomotion_objective(sideways))
        self.assertGreater(straight_score, locomotion_objective(tipped))
        self.assertGreater(straight_score, locomotion_objective(unstable))

    def test_diagonal_objective_penalizes_missing_progress_and_gait(self) -> None:
        good = {
            "window_forward_speed_m_s": [0.2, 0.2],
            "lateral_deviation_rms_per_leg_length": 0.0,
            "heading_error_rms_rad": 0.0,
            "roll_rms_rad": 0.0,
            "pitch_rms_rad": 0.0,
            "fell": False,
            "posture_failure_fraction": 0.0,
            "normalized_minimum_height_deficit": 0.0,
            "dimensionless_actuator_torque_rms": 0.0,
            "actuator_force_saturation_fraction": 0.0,
            "ground_touchdowns_per_foot": [1, 1],
            "ground_liftoffs_per_foot": [1, 1],
            "gait_coordination_fraction": 1.0,
            "mean_forward_speed_leg_lengths_s": 0.4,
            "gait_constraint_satisfied": True,
            "progress_constraint_satisfied": True,
            "raised_terrain_foot_contact_satisfied": True,
            "nonfoot_ground_contact_fraction": 0.0,
            "foot_clearance_constraint_satisfied": True,
            "maximum_swing_foot_clearance_m": [0.02, 0.02],
            "minimum_swing_foot_clearance_m": 0.01,
        }
        good_score = locomotion_objective(good, diagonal_constraints=True)
        stationary = dict(
            good, window_forward_speed_m_s=[0.0, 0.0],
            mean_forward_speed_leg_lengths_s=0.0,
            progress_constraint_satisfied=False,
            ground_touchdowns_per_foot=[0, 0],
            ground_liftoffs_per_foot=[0, 0],
            gait_constraint_satisfied=False,
        )
        self.assertGreater(good_score, locomotion_objective(stationary, diagonal_constraints=True))
        missing_terrain = dict(good, raised_terrain_foot_contact_satisfied=False)
        self.assertGreater(good_score, locomotion_objective(missing_terrain, diagonal_constraints=True))
        dragging = dict(good, foot_clearance_constraint_satisfied=False)
        self.assertGreater(good_score, locomotion_objective(dragging, diagonal_constraints=True))
        partial_lift = dict(good, maximum_swing_foot_clearance_m=[0.0, 0.005])
        self.assertGreater(good_score, locomotion_objective(partial_lift, diagonal_constraints=True))

    def test_supported_gait_excludes_fallen_steps_and_gap_transitions(self) -> None:
        contacts = np.array([[1, 0], [0, 1]] * 4, dtype=bool)
        self.assertTrue(gait_metrics(contacts, "biped", 0.05)["gait_constraint_satisfied"])
        excluded = gait_metrics(contacts, "biped", 0.05, np.zeros(8, dtype=bool))
        self.assertFalse(excluded["gait_constraint_satisfied"])
        self.assertEqual(excluded["ground_touchdowns_per_foot"], [0, 0])
        self.assertEqual(excluded["gait_coordination_fraction"], 0.0)
        gaps = gait_metrics(contacts, "biped", 0.05, np.array([1, 0] * 4, dtype=bool))
        self.assertEqual(gaps["ground_touchdowns_per_foot"], [0, 0])
        self.assertEqual(gaps["ground_liftoffs_per_foot"], [0, 0])

    def test_supported_objective_rejects_progress_from_body_supported_motion(self) -> None:
        model, adapter = make_flat_foot_standing_biped(terrain="randomized", seed=11)
        controller = CTRNN()
        controller.sensory_protocol = VISION_CONTACT_PROTOCOL
        metrics = run_episode(
            model, controller, terrain="randomized", duration=3, morphology=adapter,
            measure_supported_gait=True,
        )
        self.assertGreater(metrics["nonfoot_ground_contact_fraction"], 0.01)
        self.assertLess(
            locomotion_objective(metrics, diagonal_constraints=True, supported_walking=True),
            locomotion_objective(metrics, diagonal_constraints=True),
        )

    def test_supported_objective_runs_all_nine_with_equal_budgets(self) -> None:
        with tempfile.TemporaryDirectory() as output_dir:
            subprocess.run(
                [
                    sys.executable, "-m", "neuromechanics.train",
                    "--morphology", "all", "--controller", "all",
                    "--experimental-flat-foot-biped", "--diagonal-vision",
                    "--supported-walking-objective", "--biped-balance",
                    "--iterations", "1",
                    "--population", "2", "--duration", "0.02",
                    "--training-terrains", "randomized",
                    "--training-terrain-seeds", "11", "--output-dir", output_dir,
                ],
                check=True, capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1],
            )
            for morphology in ("hexapod", "quadruped", "biped"):
                for controller in ("cpg-rbfn", "ctrnn-cpg", "ctrnn"):
                    checkpoint = json.loads(
                        (Path(output_dir) / morphology / f"{controller}_1iter.json").read_text()
                    )
                    self.assertEqual(checkpoint["training"]["objective_version"], "supported-walking-v3")
                    self.assertEqual(checkpoint["training"]["total_rollout_evaluations"], 5)
                    self.assertEqual(
                        checkpoint["training"].get("balance_protocol"),
                        BIPED_BALANCE_PROTOCOL if morphology == "biped" else None,
                    )

    def test_randomized_terrain_is_seeded_discrete_and_height_bounded(self) -> None:
        first = make_hexapod_model(terrain="randomized", seed=17)
        repeat = make_hexapod_model(terrain="randomized", seed=17)
        other = make_hexapod_model(terrain="randomized", seed=18)
        names = [
            mujoco.mj_id2name(first, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
            for geom_id in range(first.ngeom)
        ]
        terrain_ids = [
            index for index, name in enumerate(names) if name.startswith("rough_")
        ]
        repeat_heights = [
            repeat.geom_size[index, 2] * 2.0 for index in terrain_ids
        ]
        other_heights = [
            other.geom_size[index, 2] * 2.0 for index in terrain_ids
        ]
        self.assertGreater(len(terrain_ids), 100)
        np.testing.assert_allclose(
            [first.geom_size[index, 2] * 2.0 for index in terrain_ids],
            repeat_heights,
        )
        self.assertFalse(np.array_equal(repeat_heights, other_heights))
        height_levels = np.asarray(repeat_heights) / (0.06 * 0.26)
        np.testing.assert_allclose(height_levels, np.round(height_levels), atol=1e-5)
        self.assertLessEqual(float(np.max(repeat_heights)), 0.18 * 0.26 + 1e-6)

    def test_randomized_steps_are_seeded_discrete_and_height_bounded(self) -> None:
        first = make_hexapod_model(terrain="randomized_steps", seed=17)
        repeat = make_hexapod_model(terrain="randomized_steps", seed=17)
        other = make_hexapod_model(terrain="randomized_steps", seed=18)
        names = [
            mujoco.mj_id2name(first, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
            for geom_id in range(first.ngeom)
        ]
        step_ids = [
            index for index, name in enumerate(names) if name.startswith("stepgrid_")
        ]
        repeat_heights = [
            repeat.geom_size[index, 2] * 2.0 for index in step_ids
        ]
        other_heights = [
            other.geom_size[index, 2] * 2.0
            for index in range(other.ngeom)
            if (
                mujoco.mj_id2name(other, mujoco.mjtObj.mjOBJ_GEOM, index) or ""
            ).startswith("stepgrid_")
        ]
        self.assertGreater(len(step_ids), 5)
        np.testing.assert_allclose(
            [first.geom_size[index, 2] * 2.0 for index in step_ids],
            repeat_heights,
        )
        self.assertFalse(np.array_equal(repeat_heights, other_heights))
        height_levels = np.asarray(repeat_heights) / (0.06 * 0.26)
        np.testing.assert_allclose(height_levels, np.round(height_levels), atol=1e-5)
        self.assertLessEqual(float(np.max(repeat_heights)), 0.24 * 0.26 + 1e-6)

    def test_short_episode_records_physics_and_sensor_outputs(self) -> None:
        model = make_hexapod_model()
        controller = CPG_RBFN(POLICY)
        with tempfile.TemporaryDirectory() as output_dir:
            output = Path(output_dir) / "episode"
            metrics = run_episode(
                model, controller, duration=0.2, controller_dt=0.002,
                output=output,
            )
            self.assertEqual(metrics["duration_s"], 0.2)
            self.assertEqual(len(metrics["contact_fraction_per_foot"]), 6)
            self.assertTrue(np.isfinite(metrics["distance_x_m"]))
            self.assertTrue(
                np.isfinite(metrics["lateral_deviation_rms_per_leg_length"])
            )
            self.assertEqual(metrics["straightness_limit_per_leg_length"], 0.25)
            self.assertIsInstance(metrics["straightness_constraint_satisfied"], bool)
            self.assertTrue(np.isfinite(metrics["froude_number_forward"]))
            with np.load(output.with_suffix(".npz")) as trace:
                self.assertEqual(trace["sensory_observation"].shape, (100, 57))
                self.assertEqual(trace["qpos"].shape, (100, model.nq))
                self.assertEqual(trace["neural_output"].shape, (100, 6, 3))
                self.assertEqual(trace["joint_position_target"].shape, (100, 6, 3))
                self.assertEqual(trace["actuator_force"].shape, (100, 18))
                self.assertEqual(trace["generalized_actuator_force"].shape, (100, 24))

    def test_walking_cpg_moves_hexapod_on_flat_ground(self) -> None:
        metrics = run_episode(
            make_hexapod_model(), HexapodWalkingCPG(),
            duration=6.0, controller_dt=0.002,
        )
        self.assertFalse(metrics["fell"])
        self.assertGreater(metrics["distance_x_m"], 0.4)
        self.assertTrue(metrics["gait_constraint_satisfied"])
        self.assertTrue(all(count >= 3 for count in metrics["forward_swing_count_per_foot"]))
        self.assertEqual(metrics["nonforward_swing_count_per_foot"], [0] * 6)
        self.assertGreater(min(metrics["minimum_swing_forward_displacement_m_per_foot"]), 0.05)
        self.assertLess(max(metrics["maximum_swing_foot_clearance_m"]), 0.03)
        self.assertLess(max(metrics["grounded_slip_distance_per_swing_m_per_foot"]), 0.004)

    def test_hexapod_ctrnn_cpg_uses_alternating_tripods_and_anchors_stance(self) -> None:
        controller = HexapodWalkingCTRNNCPG()
        model = make_hexapod_model(terrain="randomized", seed=0)
        reference = run_episode(
            model, HexapodWalkingCPG(), duration=6.0, controller_dt=0.002,
            terrain="randomized",
        )
        with tempfile.TemporaryDirectory() as output_dir:
            output = Path(output_dir) / "tripod"
            metrics = run_episode(
                model, controller, duration=6.0, controller_dt=0.002,
                terrain="randomized", output=output,
            )
            with np.load(output.with_suffix(".npz")) as trace:
                sensory = trace["sensory_observation"]
                self.assertGreater(float(np.max(np.abs(sensory[:, :44]))), 0.0)
        self.assertFalse(metrics["fell"])
        self.assertGreaterEqual(
            metrics["distance_x_m"], 0.75 * reference["distance_x_m"]
        )
        self.assertTrue(metrics["gait_constraint_satisfied"])
        self.assertGreaterEqual(metrics["gait_coordination_fraction"], 0.8)
        self.assertTrue(all(count >= 3 for count in metrics["ground_liftoffs_per_foot"]))
        self.assertTrue(all(count >= 3 for count in metrics["ground_touchdowns_per_foot"]))
        self.assertEqual(metrics["nonfoot_ground_contact_fraction"], 0.0)
        self.assertTrue(all(count >= 3 for count in metrics["forward_swing_count_per_foot"]))
        self.assertLess(
            max(metrics["grounded_slip_distance_per_swing_m_per_foot"]), 0.015
        )
        self.assertEqual(controller.gait_groups, ((0, 2, 4), (1, 3, 5)))
        np.testing.assert_array_equal(
            controller.phase_offsets,
            [0.0, np.pi, 0.0, np.pi, 0.0, np.pi],
        )
        self.assertEqual(controller.sensory_protocol, "contact-terrain-sensory-v2")
        self.assertEqual(controller.gait.timing_protocol, REFERENCE_CPG_TIMING)
        self.assertEqual(controller.get_trainable_parameters().shape, (46,))

    def test_hexapod_ctrnn_cpg_checkpoint_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as output_dir:
            path = Path(output_dir) / "hexapod-ctrnn-cpg.json"
            controller = HexapodWalkingCTRNNCPG()
            train_controller(
                "ctrnn-cpg", controller, make_hexapod_model(), hexapod_adapter(), path,
                iterations=1, population=2, duration=0.02,
            )
            restored = HexapodWalkingCTRNNCPG()
            load_controller_checkpoint(
                "ctrnn-cpg", restored, path,
                morphology_name="hexapod",
                morphology_model=hexapod_adapter().model_version,
            )
            np.testing.assert_allclose(
                restored.get_trainable_parameters(),
                controller.get_trainable_parameters(),
            )
            self.assertEqual(restored.sensory_protocol, "contact-terrain-sensory-v2")
            checkpoint = json.loads(path.read_text())
            checkpoint["controller_version"] = "hexapod-diagonal-pair-ctrnn-cpg-v2"
            path.write_text(json.dumps(checkpoint))
            with self.assertRaisesRegex(ValueError, "controller version"):
                load_controller_checkpoint(
                    "ctrnn-cpg", HexapodWalkingCTRNNCPG(), path,
                    morphology_name="hexapod",
                    morphology_model=hexapod_adapter().model_version,
                )

    def test_hexapod_walking_ctrnn_is_autonomous(self) -> None:
        controller = HexapodWalkingCTRNN()
        obs = replace(
            observation(), root_position=np.array([-0.12, 0.0, 0.18]),
            root_rotation=np.eye(3), terrain_height_at=lambda point: 0.0,
        )
        controller.sensory_weights.fill(0.0)
        history = []
        for _ in range(2000):
            controller.step(obs, 0.002)
            history.append(controller.state.copy())
        neural_drive = np.asarray(history)[500:, 0]
        self.assertGreater(float(np.max(neural_drive)), 0.3)
        self.assertLess(float(np.min(neural_drive)), -0.3)
        self.assertNotIsInstance(controller, (CPG_RBFN, CoupledCTRNN))
        controller.recurrent.fill(0.0)
        for _ in range(2000):
            controller.step(obs, 0.002)
        self.assertLess(float(np.max(np.abs(controller.state))), 1e-5)
        controller.reset()
        np.testing.assert_array_equal(
            controller.state, [0.22, -0.11, -0.11, -0.22, 0.11, 0.11]
        )

    def test_hexapod_walking_ctrnn_tripod_on_flat_and_randomized_terrain(self) -> None:
        for terrain, seed in (("flat", 0), ("randomized", 0), ("randomized", 1)):
            with self.subTest(terrain=terrain, seed=seed):
                controller = HexapodWalkingCTRNN()
                metrics = run_episode(
                    make_hexapod_model(terrain=terrain, seed=seed),
                    controller, duration=6.0, terrain=terrain,
                )
                self.assertEqual(controller.gait_groups, ((0, 2, 4), (1, 3, 5)))
                self.assertFalse(metrics["fell"])
                self.assertGreater(metrics["distance_x_m"], 0.35)
                self.assertGreaterEqual(metrics["gait_coordination_fraction"], 0.8)
                self.assertTrue(metrics["gait_constraint_satisfied"])
                self.assertEqual(metrics["nonfoot_ground_contact_fraction"], 0.0)
                self.assertTrue(all(count >= 4 for count in metrics["forward_swing_count_per_foot"]))
                self.assertLess(max(metrics["grounded_slip_distance_per_swing_m_per_foot"]), 0.008)

    def test_hexapod_walking_ctrnn_checkpoint_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as output_dir:
            path = Path(output_dir) / "hexapod-ctrnn.json"
            original = HexapodWalkingCTRNN()
            train_controller(
                "ctrnn", original, make_hexapod_model(), hexapod_adapter(), path,
                iterations=1, population=2, duration=0.02,
            )
            restored = HexapodWalkingCTRNN()
            load_controller_checkpoint(
                "ctrnn", restored, path, morphology_name="hexapod",
                morphology_model=hexapod_adapter().model_version,
            )
            np.testing.assert_allclose(
                original.get_trainable_parameters(), restored.get_trainable_parameters()
            )
            checkpoint = json.loads(path.read_text())
            self.assertEqual(checkpoint["training"]["sensory_protocol"], "contact-terrain-sensory-v2")
            checkpoint.pop("controller_version")
            path.write_text(json.dumps(checkpoint))
            with self.assertRaisesRegex(ValueError, "controller version"):
                load_controller_checkpoint("ctrnn", HexapodWalkingCTRNN(), path)

    def test_experimental_quadruped_walks_without_falling(self) -> None:
        with tempfile.TemporaryDirectory() as output_dir:
            for terrain, seed in (("flat", 0), ("randomized", 0), ("randomized", 4), ("randomized", 7)):
                with self.subTest(terrain=terrain, seed=seed):
                    output = Path(output_dir) / f"{terrain}-{seed}"
                    model, adapter = make_walking_quadruped(terrain=terrain, seed=seed)
                    metrics = run_episode(
                        model, QuadrupedWalkingCPG(), duration=8.0,
                        terrain=terrain, morphology=adapter, output=output,
                    )
                    self.assertFalse(metrics["fell"])
                    self.assertEqual(metrics["nonfoot_ground_contact_fraction"], 0.0)
                    self.assertGreater(metrics["distance_x_m"], 0.5)
                    self.assertTrue(all(count >= 7 for count in metrics["forward_swing_count_per_foot"]))
                    self.assertEqual(metrics["nonforward_swing_count_per_foot"], [0] * 4)
                    self.assertLess(max(metrics["grounded_slip_distance_per_swing_m_per_foot"]), 0.012)
                    with np.load(output.with_suffix(".npz")) as trace:
                        joints = trace["joint_position"]
                        self.assertLess(float(np.max(joints[:, :2, 1])), 0.0)
                        self.assertGreater(float(np.min(joints[:, :2, 2])), 0.0)

    def test_quadruped_ctrnn_cpg_shares_swing_residual_with_diagonal_pair(self) -> None:
        controller = QuadrupedWalkingCTRNNCPG()
        obs = replace(
            observation(), leg_count=4, root_position=np.array([-0.15, 0.0, 0.32]),
            root_rotation=np.eye(3), terrain_height_at=lambda point: 0.0,
            foot_position=np.zeros((6, 3)),
        )
        saw_swing = [False, False]
        for _ in range(600):
            target = controller.step(obs, 0.002)
            residual = target - controller.gait.last_target
            phase = np.arctan2(-controller.gait.oscillator[1], controller.gait.oscillator[0])
            for index, slots in enumerate(controller.neural_groups):
                np.testing.assert_allclose(residual[slots[0]], residual[slots[1]], atol=1e-12)
                leg_phase = (phase + controller.phase_offsets[slots[0]]) % (2 * np.pi)
                if leg_phase < 2 * np.pi * controller.gait.stance_duty_cycle:
                    np.testing.assert_allclose(residual[list(slots)], 0.0, atol=1e-12)
                elif np.linalg.norm(residual[slots[0]]) > 1e-6:
                    saw_swing[index] = True
        self.assertTrue(all(saw_swing))

    def test_quadruped_ctrnn_cpg_walks_on_flat_and_randomized_terrain(self) -> None:
        for terrain, seed in (("flat", 0), ("randomized", 0), ("randomized", 1)):
            with self.subTest(terrain=terrain, seed=seed):
                model, adapter = make_walking_quadruped(terrain=terrain, seed=seed)
                controller = QuadrupedWalkingCTRNNCPG()
                metrics = run_episode(
                    model, controller, duration=8.0, controller_dt=0.002,
                    terrain=terrain, morphology=adapter,
                )
                self.assertEqual(controller.gait_groups, ((0, 3), (1, 2)))
                self.assertFalse(metrics["fell"])
                self.assertGreater(metrics["distance_x_m"], 0.6)
                self.assertGreaterEqual(metrics["gait_coordination_fraction"], 0.5)
                self.assertEqual(metrics["nonfoot_ground_contact_fraction"], 0.0)
                self.assertTrue(all(count >= 5 for count in metrics["ground_liftoffs_per_foot"]))
                self.assertTrue(all(count >= 5 for count in metrics["ground_touchdowns_per_foot"]))
                self.assertLess(max(metrics["grounded_slip_distance_per_swing_m_per_foot"]), 0.01)

    def test_quadruped_ctrnn_cpg_checkpoint_rejects_generic_controller(self) -> None:
        model, adapter = make_walking_quadruped()
        with tempfile.TemporaryDirectory() as output_dir:
            path = Path(output_dir) / "quadruped-ctrnn-cpg.json"
            original = QuadrupedWalkingCTRNNCPG()
            train_controller(
                "ctrnn-cpg", original, model, adapter, path,
                iterations=1, population=2, duration=0.02,
            )
            restored = QuadrupedWalkingCTRNNCPG()
            load_controller_checkpoint(
                "ctrnn-cpg", restored, path, morphology_name="quadruped",
                morphology_model=adapter.model_version,
            )
            np.testing.assert_allclose(
                original.get_trainable_parameters(), restored.get_trainable_parameters()
            )
            checkpoint = json.loads(path.read_text())
            self.assertFalse(checkpoint["training"]["quadruped_postural_reflex"]["enabled"])
            checkpoint.pop("controller_version")
            path.write_text(json.dumps(checkpoint))
            with self.assertRaisesRegex(ValueError, "controller version"):
                load_controller_checkpoint("ctrnn-cpg", QuadrupedWalkingCTRNNCPG(), path)

    def test_quadruped_ctrnn_diagonal_readout_uses_neural_activity(self) -> None:
        class Probe(QuadrupedWalkingCTRNN):
            def _foot_targets(self, observation, dt, stride, lifts, stance):
                self.samples.append((stride.copy(), lifts.copy(), stance.copy()))
                return np.zeros((6, 3))

        controller = Probe()
        controller.samples = []
        controller.sensory_weights.fill(0.0)
        controller.readout_bias[1] = 0.01
        for _ in range(1500):
            controller.step(observation(), 0.002)
        saw_swing = [False, False]
        for stride, lift, stance in controller.samples:
            for index, slots in enumerate(((0, 2), (3, 5))):
                self.assertEqual(stance[slots[0]], stance[slots[1]])
                self.assertAlmostEqual(stride[slots[0]], stride[slots[1]])
                self.assertAlmostEqual(lift[slots[0]], lift[slots[1]])
                if stance[slots[0]]:
                    self.assertEqual(lift[slots[0]], 0.0)
                else:
                    saw_swing[index] = True
            self.assertTrue(stance[0] or stance[3])
        self.assertTrue(all(saw_swing))
        self.assertNotIsInstance(controller, (CPG_RBFN, CoupledCTRNN))
        controller.recurrent.fill(0.0)
        for _ in range(2000):
            controller.step(observation(), 0.002)
        self.assertLess(float(np.max(np.abs(controller.state))), 1e-5)
        self.assertLess(float(np.ptp(np.asarray([s[0][0] for s in controller.samples[-100:]]))), 1e-5)

    def test_quadruped_ctrnn_walks_on_flat_and_randomized_terrain(self) -> None:
        for terrain, seed in (("flat", 0), ("randomized", 0), ("randomized", 1)):
            with self.subTest(terrain=terrain, seed=seed):
                model, adapter = make_walking_quadruped(terrain=terrain, seed=seed)
                controller = QuadrupedWalkingCTRNN()
                metrics = run_episode(
                    model, controller, duration=8.0, controller_dt=0.002,
                    terrain=terrain, morphology=adapter,
                )
                self.assertEqual(controller.gait_groups, ((0, 3), (1, 2)))
                self.assertFalse(metrics["fell"])
                self.assertGreater(metrics["distance_x_m"], 0.5)
                self.assertGreaterEqual(metrics["gait_coordination_fraction"], 0.5)
                self.assertEqual(metrics["nonfoot_ground_contact_fraction"], 0.0)
                self.assertTrue(all(count >= 5 for count in metrics["forward_swing_count_per_foot"]))
                self.assertLess(max(metrics["grounded_slip_distance_per_swing_m_per_foot"]), 0.012)

    def test_quadruped_ctrnn_checkpoint_roundtrip(self) -> None:
        model, adapter = make_walking_quadruped()
        with tempfile.TemporaryDirectory() as output_dir:
            path = Path(output_dir) / "quadruped-ctrnn.json"
            original = QuadrupedWalkingCTRNN()
            train_controller(
                "ctrnn", original, model, adapter, path,
                iterations=1, population=2, duration=0.02,
            )
            restored = QuadrupedWalkingCTRNN()
            load_controller_checkpoint(
                "ctrnn", restored, path, morphology_name="quadruped",
                morphology_model=adapter.model_version,
            )
            np.testing.assert_allclose(
                original.get_trainable_parameters(), restored.get_trainable_parameters()
            )
            checkpoint = json.loads(path.read_text())
            self.assertEqual(checkpoint["training"]["sensory_protocol"], "contact-terrain-sensory-v2")
            checkpoint.pop("controller_version")
            path.write_text(json.dumps(checkpoint))
            with self.assertRaisesRegex(ValueError, "controller version"):
                load_controller_checkpoint("ctrnn", QuadrupedWalkingCTRNN(), path)

    def test_quadruped_walking_checkpoint_roundtrip(self) -> None:
        model, adapter = make_walking_quadruped()
        with tempfile.TemporaryDirectory() as output_dir:
            path = Path(output_dir) / "quadruped.json"
            original = QuadrupedWalkingCPG()
            train_controller(
                "cpg-rbfn", original, model, adapter, path,
                iterations=1, population=2, duration=0.02,
            )
            restored = QuadrupedWalkingCPG()
            load_controller_checkpoint(
                "cpg-rbfn", restored, path,
                morphology_name=adapter.name, morphology_model=adapter.model_version,
            )
            checkpoint = json.loads(path.read_text())
            np.testing.assert_array_equal(restored.get_trainable_parameters(), checkpoint["parameters"])
            old_checkpoint = dict(checkpoint, morphology_model="custom-quadruped-walking-v1")
            path.write_text(json.dumps(old_checkpoint))
            with self.assertRaisesRegex(ValueError, "morphology model"):
                load_controller_checkpoint(
                    "cpg-rbfn", QuadrupedWalkingCPG(), path,
                    morphology_name=adapter.name, morphology_model=adapter.model_version,
                )
            checkpoint.pop("controller_version")
            path.write_text(json.dumps(checkpoint))
            with self.assertRaisesRegex(ValueError, "controller version"):
                load_controller_checkpoint("cpg-rbfn", QuadrupedWalkingCPG(), path)

    def test_quadruped_terrain_queries_follow_actual_foot_placement(self) -> None:
        model, adapter = make_walking_quadruped()
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        np.testing.assert_allclose(data.qpos[:3], adapter.initial_root_position)
        for leg, names in enumerate(adapter.leg_joint_names):
            for joint, name in enumerate(names):
                joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
                self.assertAlmostEqual(
                    data.qpos[model.jnt_qposadr[joint_id]],
                    adapter.initial_joint_position[leg, joint],
                )
        angle = 0.12
        data.qpos[3:7] = (np.cos(angle / 2), np.sin(angle / 2), 0, 0)
        for leg, names in enumerate(adapter.leg_joint_names):
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, names[0])
            data.qpos[model.jnt_qposadr[joint_id]] = 0.1 if leg in (0, 2) else -0.1
        mujoco.mj_forward(model, data)
        points = []

        def terrain_height(point):
            points.append(point.copy())
            return 0.0

        root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, adapter.root_joint_name)
        rotation = data.xmat[model.jnt_bodyid[root_id]].reshape(3, 3).copy()
        obs = replace(
            observation(), root_position=data.qpos[:3].copy(),
            root_rotation=rotation, terrain_height_at=terrain_height,
        )
        QuadrupedWalkingCPG().step(obs, 0.002)
        foot_y = [
            data.geom_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, names[0]), 1]
            for names in adapter.foot_geom_names
        ]
        np.testing.assert_allclose(np.asarray(points[:4])[:, 1], foot_y, atol=0.004)

    def test_ramp_contact_forces_remain_bounded(self) -> None:
        model = make_hexapod_model(terrain="ramp", seed=7)
        with tempfile.TemporaryDirectory() as output_dir:
            output = Path(output_dir) / "ramp"
            metrics = run_episode(
                model, HexapodWalkingCPG(), duration=6.0, controller_dt=0.002,
                terrain="ramp", output=output,
            )
            self.assertFalse(metrics["fell"])
            self.assertGreater(metrics["terrain_interaction_fraction"], 0.0)
            with np.load(output.with_suffix(".npz")) as trace:
                total_normal_force = trace["foot_contact_force"].sum(axis=1)
            body_weight = metrics["body_mass_kg"] * 9.81
            self.assertLess(float(total_normal_force.max()), 10.0 * body_weight)

    def test_hexapod_responds_to_terrain_height_and_swing_contact(self) -> None:
        base = replace(
            observation(), root_position=np.array([0.0, 0.0, 0.18]),
            root_rotation=np.eye(3), terrain_height_at=lambda point: 0.0,
        )
        raised = replace(
            base, terrain_height_at=lambda point: 0.03 if point[0] > 0.2 and point[1] > 0.05 else 0.0,
        )
        touching = replace(base, foot_contact=np.array([True, False, False, False, False, False]))
        controllers = [HexapodWalkingCPG() for _ in range(3)]
        for step in range(400):
            outputs = [
                controller.step(obs, 0.002)
                for controller, obs in zip(
                    controllers, (base, raised, touching if step >= 300 else base)
                )
            ]

        def foot_height(target):
            hip, knee = target[0, 1:]
            return -0.09 * np.sin(hip) - 0.11 * np.sin(hip + knee)

        self.assertGreater(foot_height(outputs[1]) - foot_height(outputs[0]), 0.025)
        self.assertGreater(foot_height(outputs[2]) - foot_height(outputs[0]), 0.01)

    def test_hexapod_walks_random_terrain_with_outward_knees(self) -> None:
        with tempfile.TemporaryDirectory() as output_dir:
            for seed in (0, 1, 4, 5, 7):
                with self.subTest(seed=seed):
                    output = Path(output_dir) / str(seed)
                    metrics = run_episode(
                        make_hexapod_model(terrain="randomized", seed=seed),
                        HexapodWalkingCPG(), duration=6.0, terrain="randomized",
                        output=output,
                    )
                    self.assertFalse(metrics["fell"])
                    self.assertGreater(metrics["distance_x_m"], 0.3)
                    self.assertGreaterEqual(metrics["gait_coordination_fraction"], 0.6)
                    self.assertLess(metrics["nonfoot_ground_contact_fraction"], 0.01)
                    self.assertTrue(metrics["foot_clearance_constraint_satisfied"])
                    self.assertTrue(all(count >= 2 for count in metrics["ground_touchdowns_per_foot"]))
                    self.assertTrue(all(count >= 3 for count in metrics["forward_swing_count_per_foot"]))
                    self.assertEqual(metrics["nonforward_swing_count_per_foot"], [0] * 6)
                    self.assertGreater(min(metrics["minimum_swing_forward_displacement_m_per_foot"]), 0.005)
                    self.assertLess(max(metrics["grounded_slip_distance_per_swing_m_per_foot"]), 0.01)
                    with np.load(output.with_suffix(".npz")) as trace:
                        joints = trace["joint_position"]
                        self.assertGreater(float(np.min(joints[:, :, 1] + joints[:, :, 2])), np.pi / 2)
                        np.testing.assert_array_equal(trace["sensory_observation"][:, :44], 0)
                        np.testing.assert_array_equal(trace["sensory_observation"][:, 50:], 0)
                        self.assertEqual(trace["foot_position_world"].shape, (3000, 6, 3))

    def test_hexapod_keeps_stepping_on_changing_terrain(self) -> None:
        metrics = run_episode(
            make_hexapod_model(terrain="randomized", seed=7),
            HexapodWalkingCPG(), duration=12.0, terrain="randomized",
        )
        self.assertFalse(metrics["fell"])
        self.assertGreater(metrics["distance_x_m"], 0.75)
        self.assertGreater(metrics["gait_coordination_fraction"], 0.75)
        self.assertEqual(metrics["nonfoot_ground_contact_fraction"], 0.0)
        self.assertTrue(all(count >= 8 for count in metrics["forward_swing_count_per_foot"]))
        self.assertLess(max(metrics["grounded_slip_distance_per_swing_m_per_foot"]), 0.009)

    def test_ground_slip_uses_contact_point_velocity(self) -> None:
        model = make_hexapod_model()
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        data.qpos[2] -= 0.005
        data.qvel[:6] = (0.1, 0.05, 0.0, 0.2, -0.1, 0.3)
        mujoco.mj_forward(model, data)
        feet = tuple(
            {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"foot{leg}")}
            for leg in range(6)
        )
        ground = set(np.flatnonzero(model.geom_bodyid == 0))
        slip, loaded = _foot_ground_slip(model, data, feet, ground)
        self.assertTrue(np.any(loaded))
        leg = int(np.flatnonzero(loaded)[0])
        foot = next(iter(feet[leg]))
        contact = next(
            data.contact[index]
            for index in range(data.ncon)
            if (data.contact[index].geom1 == foot and data.contact[index].geom2 in ground)
            or (data.contact[index].geom2 == foot and data.contact[index].geom1 in ground)
        )
        jacobian = np.zeros((3, model.nv))
        mujoco.mj_jac(model, data, jacobian, None, contact.pos, int(model.geom_bodyid[foot]))
        velocity = jacobian @ data.qvel
        normal = contact.frame[:3]
        expected = np.linalg.norm(velocity - normal * np.dot(velocity, normal))
        self.assertAlmostEqual(slip[leg], expected, places=10)

    def test_hexapod_checkpoint_preserves_contact_terrain_protocol(self) -> None:
        with tempfile.TemporaryDirectory() as output_dir:
            path = Path(output_dir) / "hexapod.json"
            controller = HexapodWalkingCPG()
            train_controller(
                "cpg-rbfn", controller, make_hexapod_model(), hexapod_adapter(), path,
                iterations=1, population=2, duration=0.02,
            )
            restored = HexapodWalkingCPG()
            load_controller_checkpoint(
                "cpg-rbfn", restored, path,
                morphology_name="hexapod", morphology_model=hexapod_adapter().model_version,
            )
            np.testing.assert_array_equal(
                restored.get_trainable_parameters(), controller.get_trainable_parameters()
            )
            self.assertEqual(restored.sensory_protocol, "contact-terrain-v1")
            self.assertEqual(restored.timing_protocol, REFERENCE_CPG_TIMING)
            checkpoint = json.loads(path.read_text())
            checkpoint.pop("controller_version")
            path.write_text(json.dumps(checkpoint))
            with self.assertRaisesRegex(ValueError, "controller version"):
                load_controller_checkpoint(
                    "cpg-rbfn", HexapodWalkingCPG(), path,
                    morphology_name="hexapod", morphology_model=hexapod_adapter().model_version,
                )

    def test_every_controller_is_wired_to_each_supported_morphology(self) -> None:
        cases = (
            ("hexapod", make_hexapod_model, hexapod_adapter, 18, 6, 25, 24),
            ("quadruped", make_quadruped_model, quadruped_adapter, 12, 4, 19, 18),
            ("biped", make_biped_model, biped_adapter, 6, 2, 13, 12),
        )
        controller_factories = (
            ("cpg-rbfn", lambda: CPG_RBFN(POLICY)),
            ("ctrnn-cpg", CoupledCTRNN),
            ("ctrnn", CTRNN),
        )
        with tempfile.TemporaryDirectory() as output_dir:
            for (
                morphology_name, model_factory, adapter_factory, nu, leg_count,
                nq, nv,
            ) in cases:
                model = model_factory()
                adapter = adapter_factory()
                self.assertEqual(model.nu, nu)
                self.assertEqual((model.nq, model.nv), (nq, nv))
                self.assertEqual(adapter.leg_count, leg_count)
                for controller_name, controller_factory in controller_factories:
                    with self.subTest(
                        morphology=morphology_name, controller=controller_name
                    ):
                        output = Path(output_dir) / f"{morphology_name}_{controller_name}"
                        metrics = run_episode(
                            model,
                            controller_factory(),
                            duration=6.0,
                            controller_dt=0.002,
                            morphology=adapter,
                            output=output,
                        )
                        self.assertEqual(metrics["morphology"], morphology_name)
                        self.assertIsInstance(metrics["fell"], bool)
                        with np.load(output.with_suffix(".npz")) as trace:
                            self.assertEqual(
                                trace["joint_position_target"].shape,
                                (3000, leg_count, 3),
                            )
                            self.assertEqual(
                                trace["actuator_force"].shape, (3000, nu)
                            )
                            self.assertEqual(
                                trace["sensory_observation"].shape, (3000, 57)
                            )
                            self.assertTrue(
                                np.all(np.isfinite(trace["joint_position_target"]))
                            )
                            self.assertGreater(
                                int(trace["sensory_observation"][:, 44:50].sum()),
                                0,
                            )
                            self.assertGreater(
                                float(np.max(np.abs(trace["actuator_force"]))), 0.0
                            )
                            self.assertGreater(
                                int(trace["foot_contact"].sum()), 0
                            )

    def test_training_saves_reloadable_biped_checkpoint(self) -> None:
        controller = CoupledCTRNN()
        with tempfile.TemporaryDirectory() as output_dir:
            checkpoint_path = Path(output_dir) / "biped-ctrnn-cpg.json"
            scenarios = [
                (make_biped_model(terrain="randomized", seed=seed), "randomized", seed)
                for seed in (31, 32)
            ]
            checkpoint = train_controller(
                "ctrnn-cpg",
                controller,
                scenarios[0][0],
                biped_adapter(),
                checkpoint_path,
                iterations=1,
                population=2,
                duration=0.2,
                seed=3,
                target_speed_m_s=0.2,
                training_scenarios=scenarios,
            )
            self.assertTrue(checkpoint_path.is_file())
            self.assertEqual(checkpoint["morphology"], "biped")
            self.assertEqual(
                checkpoint["morphology_model"], biped_adapter().model_version
            )
            history = checkpoint["training"]["history"]
            self.assertEqual(len(history), 2)
            self.assertEqual(len(history[1]["candidate_scores"]), 4)
            self.assertEqual(checkpoint["training"]["total_rollout_evaluations"], 10)
            self.assertEqual(
                checkpoint["training"]["objective_version"], "speed-track-discrete-v3"
            )
            self.assertIn(
                "normalized_minimum_height_deficit",
                checkpoint["training"]["trained_metrics"]["scenario_metrics"][0],
            )
            self.assertEqual(
                checkpoint["training"]["training_terrain_seeds"], [31, 32]
            )
            self.assertEqual(
                len(checkpoint["training"]["trained_metrics"]["scenario_metrics"]),
                2,
            )
            self.assertEqual(
                checkpoint["training"]["target_speed_m_s"], 0.2,
            )
            self.assertEqual(len(history[1]["best_parameters"]), 46)
            self.assertEqual(len(history[0]["best_parameters"]), 46)
            restored = CoupledCTRNN()
            load_controller_checkpoint(
                "ctrnn-cpg",
                restored,
                checkpoint_path,
                morphology_name="biped",
                morphology_model=biped_adapter().model_version,
            )
            np.testing.assert_allclose(
                restored.get_trainable_parameters(), checkpoint["parameters"]
            )
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_controller_checkpoint(
                    "ctrnn-cpg",
                    CoupledCTRNN(),
                    checkpoint_path,
                    morphology_name="quadruped",
                )
            with self.assertRaisesRegex(ValueError, "morphology model"):
                load_controller_checkpoint(
                    "ctrnn-cpg",
                    CoupledCTRNN(),
                    checkpoint_path,
                    morphology_name="biped",
                    morphology_model="different-biped-model",
                )


if __name__ == "__main__":
    unittest.main()
