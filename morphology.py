from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace

import mujoco
import numpy as np

from .world import (
    FOOT_GEOM_NAMES,
    INITIAL_JOINT_POSITION,
    JOINT_LIMITS,
    LEG_JOINT_NAMES,
    MOTOR_SIGN,
    _terrain,
)


@dataclass(frozen=True)
class MorphologyAdapter:
    name: str
    model_version: str
    root_joint_name: str
    leg_joint_names: tuple[tuple[str, str, str], ...]
    actuator_names: tuple[tuple[str, str, str], ...]
    foot_geom_names: tuple[tuple[str, ...], ...]
    controller_leg_indices: tuple[int, ...]
    joint_limits: np.ndarray
    joint_signs: np.ndarray
    controller_reference: np.ndarray
    morphology_reference: np.ndarray
    characteristic_length_m: float
    initial_root_position: np.ndarray
    initial_joint_position: np.ndarray
    actuator_kp: float
    actuator_kv: float
    actuator_force_limit: float
    ankle_actuator_names: tuple[tuple[str, str], ...] = ()
    ankle_actuator_kp: float | None = None
    ankle_actuator_kv: float | None = None
    ankle_actuator_force_limit: float | None = None

    @property
    def leg_count(self) -> int:
        return len(self.leg_joint_names)


HEXAPOD_CONTROLLER_REFERENCE = np.zeros(3, dtype=float)


def hexapod_adapter() -> MorphologyAdapter:
    return MorphologyAdapter(
        name="hexapod",
        model_version="morf-like-hexapod-outward-knee-v2",
        root_joint_name="root",
        leg_joint_names=LEG_JOINT_NAMES,
        actuator_names=tuple(
            tuple(f"servo_{joint}" for joint in names)
            for names in LEG_JOINT_NAMES
        ),
        foot_geom_names=tuple((name,) for name in FOOT_GEOM_NAMES),
        controller_leg_indices=(0, 1, 2, 3, 4, 5),
        joint_limits=np.tile(JOINT_LIMITS, (6, 1, 1)),
        joint_signs=MOTOR_SIGN.copy(),
        controller_reference=HEXAPOD_CONTROLLER_REFERENCE.copy(),
        morphology_reference=HEXAPOD_CONTROLLER_REFERENCE.copy(),
        characteristic_length_m=0.26,
        initial_root_position=np.array([-0.12, 0.0, 0.18]),
        initial_joint_position=INITIAL_JOINT_POSITION.copy(),
        actuator_kp=24.0,
        actuator_kv=1.5,
        actuator_force_limit=6.0,
    )


SOLO12_LEG_JOINT_NAMES = (
    ("FL_HAA", "FL_HFE", "FL_KFE"),
    ("FR_HAA", "FR_HFE", "FR_KFE"),
    ("HL_HAA", "HL_HFE", "HL_KFE"),
    ("HR_HAA", "HR_HFE", "HR_KFE"),
)
SOLO12_FOOT_GEOM_NAMES = ("foot_FL", "foot_FR", "foot_HL", "foot_HR")
SOLO12_CONTROLLER_LEG_INDICES = (0, 3, 5, 2)
SOLO12_CONTROLLER_REFERENCE = np.array([0.0, 1.65, -0.45], dtype=float)
SOLO12_MORPHOLOGY_REFERENCE = np.array([0.0, 0.8, -1.6], dtype=float)
SOLO12_JOINT_LIMITS = np.tile(
    np.array([[-2.8, 2.8], [-2.8, 2.8], [-2.8, 2.8]], dtype=float),
    (4, 1, 1),
)
SOLO12_JOINT_SIGNS = np.ones((4, 3), dtype=float)
SOLO12_LENGTH_M = 0.32
SOLO12_BASE_MASS_KG = 1.16115091
SOLO12_BASE_INERTIA = (0.00578574, 0.01938108, 0.02476124)


def make_solo12_model(
    *, terrain: str = "flat", seed: int = 0, timestep: float = 0.001,
    actuator_kp: float = 8.0, actuator_kv: float = 0.2,
    actuator_force_limit: float = 2.5,
) -> mujoco.MjModel:
    """Build the legacy Solo12-derived MJCF; current experiments use the custom quadruped."""
    if timestep <= 0 or actuator_kp <= 0 or actuator_kv < 0 or actuator_force_limit <= 0:
        raise ValueError("invalid timestep or actuator settings")
    root = ET.Element("mujoco", model="neuromechanics_solo12_generated")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(
        root,
        "option",
        {
            "timestep": str(timestep),
            "gravity": "0 0 -9.81",
            "integrator": "implicitfast",
            "solver": "Newton",
            "iterations": "80",
        },
    )
    default = ET.SubElement(root, "default")
    ET.SubElement(
        default, "joint",
        {"damping": "0.05", "armature": "0.005", "limited": "true"},
    )
    ET.SubElement(
        default,
        "geom",
        {
            "condim": "3",
            "friction": "1 0.005 0.0001",
            "density": "0",
        },
    )
    worldbody = ET.SubElement(root, "worldbody")
    _terrain(worldbody, terrain, seed, SOLO12_LENGTH_M)

    base = ET.SubElement(
        worldbody, "body", {"name": "floating_base", "pos": "0 0 0.32"}
    )
    ET.SubElement(base, "freejoint", {"name": "root_freejoint"})
    ET.SubElement(
        base,
        "inertial",
        {
            "pos": "0 0 0",
            "mass": str(SOLO12_BASE_MASS_KG),
            "diaginertia": " ".join(map(str, SOLO12_BASE_INERTIA)),
        },
    )
    ET.SubElement(
        base,
        "geom",
        {
            "name": "base_collision",
            "type": "box",
            "size": "0.14 0.095 0.035",
            "rgba": "0.72 0.74 0.78 1",
            "contype": "1",
            "conaffinity": "1",
        },
    )

    for label, fore_aft_sign, side_sign in (
        ("FL", 1.0, 1.0),
        ("FR", 1.0, -1.0),
        ("HL", -1.0, 1.0),
        ("HR", -1.0, -1.0),
    ):
        shoulder = ET.SubElement(
            base,
            "body",
            {
                "name": f"{label}_SHOULDER",
                "pos": f"{fore_aft_sign * 0.1946} {side_sign * 0.0875} 0",
            },
        )
        ET.SubElement(
            shoulder,
            "joint",
            {
                "name": f"{label}_HAA",
                "axis": "1 0 0",
                "range": "-2.8 2.8",
            },
        )
        ET.SubElement(
            shoulder,
            "inertial",
            {
                "pos": f"{-fore_aft_sign * 0.078707} {side_sign * 0.01} 0",
                "mass": "0.14853845",
                "fullinertia": (
                    f"0.00003024 0.00041193 0.00041107 "
                    f"{side_sign * 0.00004671} 0 0"
                ),
            },
        )
        ET.SubElement(
            shoulder,
            "geom",
            {
                "type": "capsule",
                "fromto": "0 0 0 0.025 0 0",
                "size": "0.025",
                "rgba": "0.3 0.32 0.36 1",
                "contype": "0",
                "conaffinity": "0",
            },
        )

        upper = ET.SubElement(
            shoulder,
            "body",
            {"name": f"{label}_UPPER_LEG", "pos": f"0 {side_sign * 0.014} 0"},
        )
        ET.SubElement(
            upper,
            "joint",
            {
                "name": f"{label}_HFE",
                "axis": "0 1 0",
                "range": "-2.8 2.8",
            },
        )
        ET.SubElement(
            upper,
            "inertial",
            {
                "pos": (
                    f"{side_sign * 0.00001377} "
                    f"{side_sign * 0.01935853} -0.078707"
                ),
                "mass": "0.14853845",
                "fullinertia": (
                    f"0.00041107 0.00041193 0.00003024 "
                    f"0 0 {side_sign * 0.00004671}"
                ),
            },
        )
        ET.SubElement(
            upper,
            "geom",
            {
                "type": "capsule",
                "fromto": f"0 0 0 0 {side_sign * 0.02345} -0.16",
                "size": "0.015",
                "rgba": "0.38 0.4 0.44 1",
                "contype": "0",
                "conaffinity": "0",
            },
        )

        lower = ET.SubElement(
            upper,
            "body",
            {
                "name": f"{label}_LOWER_LEG",
                "pos": f"0 {side_sign * 0.03745} -0.16",
            },
        )
        ET.SubElement(
            lower,
            "joint",
            {
                "name": f"{label}_KFE",
                "axis": "0 1 0",
                "range": "-2.8 2.8",
            },
        )
        ET.SubElement(
            lower,
            "inertial",
            {
                "pos": f"0 {side_sign * 0.00787644} -0.08928215",
                "mass": "0.03070001",
                "fullinertia": (
                    f"0.00012024 0.00012029 0.00000216 "
                    f"0 0 {side_sign * 0.00000305}"
                ),
            },
        )
        ET.SubElement(
            lower,
            "geom",
            {
                "type": "capsule",
                "fromto": f"0 0 0 0 {side_sign * 0.008} -0.16",
                "size": "0.009",
                "rgba": "0.48 0.5 0.54 1",
                "contype": "0",
                "conaffinity": "0",
            },
        )
        foot = ET.SubElement(
            lower,
            "body",
            {
                "name": f"{label}_FOOT",
                "pos": f"0 {side_sign * 0.008} -0.16",
            },
        )
        ET.SubElement(
            foot,
            "inertial",
            {
                "pos": "0 0 0.00035767",
                "mass": "0.00693606",
                "diaginertia": "0.00000057 0.00000084 0.00000053",
            },
        )
        ET.SubElement(
            foot,
            "geom",
            {
                "name": f"foot_{label}",
                "type": "sphere",
                "size": "0.022",
                "rgba": "0.15 0.15 0.18 1",
                "contype": "1",
                "conaffinity": "1",
            },
        )

    actuators = ET.SubElement(root, "actuator")
    for leg_names in SOLO12_LEG_JOINT_NAMES:
        for joint_name in leg_names:
            ET.SubElement(
                actuators,
                "position",
                {
                    "name": f"servo_{joint_name}",
                    "joint": joint_name,
                    "kp": str(actuator_kp),
                    "kv": str(actuator_kv),
                    "ctrlrange": "-2.8 2.8",
                    "forcerange": f"{-actuator_force_limit} {actuator_force_limit}",
                    "forcelimited": "true",
                },
            )

    initial_qpos = [0.0, 0.0, 0.32, 1.0, 0.0, 0.0, 0.0]
    initial_qpos.extend(
        value
        for _ in range(4)
        for value in SOLO12_MORPHOLOGY_REFERENCE
    )
    keyframe = ET.SubElement(root, "keyframe")
    ET.SubElement(
        keyframe,
        "key",
        {"name": "standing", "qpos": " ".join(map(str, initial_qpos))},
    )
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def solo12_adapter() -> MorphologyAdapter:
    return MorphologyAdapter(
        name="solo12",
        model_version="solo12-generated-mjcf-v1",
        root_joint_name="root_freejoint",
        leg_joint_names=SOLO12_LEG_JOINT_NAMES,
        actuator_names=tuple(
            tuple(f"servo_{joint}" for joint in names)
            for names in SOLO12_LEG_JOINT_NAMES
        ),
        foot_geom_names=tuple((name,) for name in SOLO12_FOOT_GEOM_NAMES),
        controller_leg_indices=SOLO12_CONTROLLER_LEG_INDICES,
        joint_limits=SOLO12_JOINT_LIMITS.copy(),
        joint_signs=SOLO12_JOINT_SIGNS.copy(),
        controller_reference=SOLO12_CONTROLLER_REFERENCE.copy(),
        morphology_reference=SOLO12_MORPHOLOGY_REFERENCE.copy(),
        characteristic_length_m=SOLO12_LENGTH_M,
        initial_root_position=np.array([0.0, 0.0, 0.32]),
        initial_joint_position=np.tile(SOLO12_MORPHOLOGY_REFERENCE, (4, 1)),
        actuator_kp=8.0,
        actuator_kv=0.2,
        actuator_force_limit=2.5,
    )


QUADRUPED_LEG_JOINT_NAMES = (
    ("front_left_abduction", "front_left_hip", "front_left_knee"),
    ("front_right_abduction", "front_right_hip", "front_right_knee"),
    ("rear_left_abduction", "rear_left_hip", "rear_left_knee"),
    ("rear_right_abduction", "rear_right_hip", "rear_right_knee"),
)
QUADRUPED_FOOT_GEOM_NAMES = (
    "foot_front_left",
    "foot_front_right",
    "foot_rear_left",
    "foot_rear_right",
)
QUADRUPED_CONTROLLER_LEG_INDICES = (0, 3, 5, 2)
QUADRUPED_CONTROLLER_REFERENCE = np.array([0.0, 1.65, -0.45], dtype=float)
QUADRUPED_MORPHOLOGY_REFERENCE = np.array([0.0, 0.6, -1.2], dtype=float)
QUADRUPED_JOINT_LIMITS = np.tile(
    np.array([[-0.65, 0.65], [-1.25, 1.25], [-1.8, 1.2]], dtype=float),
    (4, 1, 1),
)
QUADRUPED_JOINT_SIGNS = np.ones((4, 3), dtype=float)
QUADRUPED_LENGTH_M = 0.34
QUADRUPED_INITIAL_ROOT_POSITION = np.array([0.0, 0.0, 0.32])
QUADRUPED_INITIAL_JOINT_POSITION = np.tile(QUADRUPED_MORPHOLOGY_REFERENCE, (4, 1))


def make_quadruped_xml(
    *, terrain: str = "flat", seed: int = 0, timestep: float = 0.001,
    actuator_kp: float = 18.0, actuator_kv: float = 0.7,
    actuator_force_limit: float = 5.5,
) -> str:
    if timestep <= 0 or actuator_kp <= 0 or actuator_kv < 0 or actuator_force_limit <= 0:
        raise ValueError("invalid timestep or actuator settings")
    root = ET.Element("mujoco", model="custom_quadruped_v1")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(
        root,
        "option",
        {
            "timestep": str(timestep),
            "gravity": "0 0 -9.81",
            "integrator": "implicitfast",
            "solver": "Newton",
            "iterations": "80",
        },
    )
    default = ET.SubElement(root, "default")
    ET.SubElement(
        default, "joint",
        {"damping": "0.08", "armature": "0.01", "limited": "true"},
    )
    ET.SubElement(
        default,
        "geom",
        {"condim": "3", "friction": "1 0.005 0.0001", "density": "0"},
    )
    worldbody = ET.SubElement(root, "worldbody")
    _terrain(worldbody, terrain, seed, QUADRUPED_LENGTH_M)

    torso = ET.SubElement(
        worldbody,
        "body",
        {"name": "quadruped_torso", "pos": "0 0 0.32"},
    )
    ET.SubElement(torso, "freejoint", {"name": "quadruped_root"})
    ET.SubElement(
        torso,
        "inertial",
        {
            "pos": "0 0 0",
            "mass": "2.8",
            "diaginertia": "0.0108 0.0388 0.0467",
        },
    )
    ET.SubElement(
        torso,
        "geom",
        {
            "name": "quadruped_torso_geom",
            "type": "box",
            "size": "0.20 0.10 0.045",
            "rgba": "0.24 0.36 0.48 1",
        },
    )

    legs = (
        ("front_left", 0.15, 0.10),
        ("front_right", 0.15, -0.10),
        ("rear_left", -0.15, 0.10),
        ("rear_right", -0.15, -0.10),
    )
    initial_qpos = [*QUADRUPED_INITIAL_ROOT_POSITION, 1.0, 0.0, 0.0, 0.0]
    for leg_index, (label, x_offset, y_offset) in enumerate(legs):
        hip = ET.SubElement(
            torso,
            "body",
            {
                "name": f"{label}_hip",
                "pos": f"{x_offset} {y_offset} -0.02",
            },
        )
        ET.SubElement(
            hip,
            "joint",
            {
                "name": f"{label}_abduction",
                "axis": "1 0 0",
                "range": "-0.65 0.65",
            },
        )
        ET.SubElement(
            hip,
            "inertial",
            {
                "pos": "0 0 0",
                "mass": "0.04",
                "diaginertia": "0.00004 0.00004 0.00004",
            },
        )
        ET.SubElement(
            hip,
            "geom",
            {
                "name": f"{label}_abduction_housing",
                "type": "capsule",
                "fromto": "0 0 0 0 0 -0.035",
                "size": "0.03",
                "rgba": "0.38 0.42 0.48 1",
                "contype": "0",
                "conaffinity": "0",
            },
        )
        thigh = ET.SubElement(
            hip, "body", {"name": f"{label}_thigh", "pos": "0 0 0"}
        )
        ET.SubElement(
            thigh,
            "joint",
            {
                "name": f"{label}_hip",
                "axis": "0 1 0",
                "range": "-1.25 1.25",
            },
        )
        ET.SubElement(
            thigh,
            "inertial",
            {
                "pos": "0 0 -0.085",
                "mass": "0.18",
                "diaginertia": "0.00055 0.00055 0.00009",
            },
        )
        ET.SubElement(
            thigh,
            "geom",
            {
                "name": f"{label}_upper_leg_geom",
                "type": "capsule",
                "fromto": "0 0 0 0 0 -0.17",
                "size": "0.025",
                "rgba": "0.38 0.42 0.48 1",
                "contype": "0",
                "conaffinity": "0",
            },
        )
        shin = ET.SubElement(
            thigh, "body", {"name": f"{label}_shin", "pos": "0 0 -0.17"}
        )
        ET.SubElement(
            shin,
            "joint",
            {
                "name": f"{label}_knee",
                "axis": "0 1 0",
                "range": "-1.8 1.2",
            },
        )
        ET.SubElement(
            shin,
            "inertial",
            {
                "pos": "0 0 -0.085",
                "mass": "0.12",
                "diaginertia": "0.00030 0.00030 0.00005",
            },
        )
        ET.SubElement(
            shin,
            "geom",
            {
                "name": f"{label}_lower_leg_geom",
                "type": "capsule",
                "fromto": "0 0 0 0 0 -0.17",
                "size": "0.018",
                "rgba": "0.52 0.56 0.62 1",
                "contype": "0",
                "conaffinity": "0",
            },
        )
        foot = ET.SubElement(
            shin,
            "body",
            {"name": f"{label}_foot", "pos": "0.025 0 -0.17"},
        )
        ET.SubElement(
            foot,
            "inertial",
            {
                "pos": "0 0 0",
                "mass": "0.04",
                "diaginertia": "0.000025 0.000025 0.00004",
            },
        )
        ET.SubElement(
            foot,
            "geom",
            {
                "name": f"foot_{label}",
                "type": "sphere",
                "size": "0.024",
                "rgba": "0.12 0.14 0.17 1",
                "contype": "1",
                "conaffinity": "1",
            },
        )
        initial_qpos.extend(QUADRUPED_INITIAL_JOINT_POSITION[leg_index])

    actuators = ET.SubElement(root, "actuator")
    for leg_names in QUADRUPED_LEG_JOINT_NAMES:
        for joint_name in leg_names:
            ET.SubElement(
                actuators,
                "position",
                {
                    "name": f"servo_{joint_name}",
                    "joint": joint_name,
                    "kp": str(actuator_kp),
                    "kv": str(actuator_kv),
                    "ctrlrange": "-2 2",
                    "forcerange": f"{-actuator_force_limit} {actuator_force_limit}",
                    "forcelimited": "true",
                },
            )
    keyframe = ET.SubElement(root, "keyframe")
    ET.SubElement(
        keyframe,
        "key",
        {"name": "standing", "qpos": " ".join(map(str, initial_qpos))},
    )
    return ET.tostring(root, encoding="unicode")


def make_quadruped_model(
    *, terrain: str = "flat", seed: int = 0, timestep: float = 0.001,
    actuator_kp: float = 18.0, actuator_kv: float = 0.7,
    actuator_force_limit: float = 5.5,
) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(
        make_quadruped_xml(
            terrain=terrain, seed=seed, timestep=timestep,
            actuator_kp=actuator_kp, actuator_kv=actuator_kv,
            actuator_force_limit=actuator_force_limit,
        )
    )


def quadruped_adapter() -> MorphologyAdapter:
    return MorphologyAdapter(
        name="quadruped",
        model_version="custom-quadruped-v1",
        root_joint_name="quadruped_root",
        leg_joint_names=QUADRUPED_LEG_JOINT_NAMES,
        actuator_names=tuple(
            tuple(f"servo_{joint}" for joint in names)
            for names in QUADRUPED_LEG_JOINT_NAMES
        ),
        foot_geom_names=tuple((name,) for name in QUADRUPED_FOOT_GEOM_NAMES),
        controller_leg_indices=QUADRUPED_CONTROLLER_LEG_INDICES,
        joint_limits=QUADRUPED_JOINT_LIMITS.copy(),
        joint_signs=QUADRUPED_JOINT_SIGNS.copy(),
        controller_reference=QUADRUPED_CONTROLLER_REFERENCE.copy(),
        morphology_reference=QUADRUPED_MORPHOLOGY_REFERENCE.copy(),
        characteristic_length_m=QUADRUPED_LENGTH_M,
        initial_root_position=QUADRUPED_INITIAL_ROOT_POSITION.copy(),
        initial_joint_position=QUADRUPED_INITIAL_JOINT_POSITION.copy(),
        actuator_kp=18.0,
        actuator_kv=0.7,
        actuator_force_limit=5.5,
    )


def make_walking_quadruped(
    *, terrain: str = "flat", seed: int = 0, timestep: float = 0.001,
) -> tuple[mujoco.MjModel, MorphologyAdapter]:
    model = make_quadruped_model(
        terrain=terrain, seed=seed, timestep=timestep,
        actuator_kp=36.0, actuator_kv=1.5, actuator_force_limit=12.0,
    )
    model.opt.impratio = 3.0
    joint_limits = QUADRUPED_JOINT_LIMITS.copy()
    initial_joints = QUADRUPED_INITIAL_JOINT_POSITION.copy()
    for leg in range(2):
        joint_limits[leg, 2] = (0.2, 2.4)
        initial_joints[leg, 1:] = (-0.75, 1.49)
        joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, QUADRUPED_LEG_JOINT_NAMES[leg][2]
        )
        model.jnt_range[joint_id] = joint_limits[leg, 2]
        actuator_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR,
            f"servo_{QUADRUPED_LEG_JOINT_NAMES[leg][2]}",
        )
        model.actuator_ctrlrange[actuator_id] = joint_limits[leg, 2]
        for joint_name, position in zip(QUADRUPED_LEG_JOINT_NAMES[leg], initial_joints[leg]):
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            model.key_qpos[0, model.jnt_qposadr[joint_id]] = position
    model.key_qpos[0, :3] = (-0.15, 0.0, 0.32)
    adapter = replace(
        quadruped_adapter(),
        model_version="custom-quadruped-type-b-walking-v2",
        joint_limits=joint_limits,
        initial_joint_position=initial_joints,
        initial_root_position=np.array([-0.15, 0.0, 0.32]),
        actuator_kp=36.0,
        actuator_kv=1.5,
        actuator_force_limit=12.0,
    )
    return model, adapter


BIPED_LEG_JOINT_NAMES = (
    ("R_HAA", "R_HFE", "R_KFE"),
    ("L_HAA", "L_HFE", "L_KFE"),
)
BIPED_FOOT_GEOM_NAMES = ("footR", "footL")
BIPED_CONTROLLER_LEG_INDICES = (0, 1)
BIPED_CONTROLLER_REFERENCE = np.array([0.0, 1.65, -0.45], dtype=float)
BIPED_MORPHOLOGY_REFERENCE = np.array([0.0, 0.15, 0.1], dtype=float)
BIPED_HIP_OFFSETS_M = np.array([[0.0, 0.085, -0.06], [0.0, -0.085, -0.06]])
BIPED_THIGH_LENGTH_M = 0.25
BIPED_SHIN_LENGTH_M = 0.25
BIPED_FOOT_GEOM_OFFSET_M = np.array([0.015, 0.0, -0.015])
BIPED_FOOT_HALF_SIZE_M = np.array([0.065, 0.04, 0.018])
BIPED_JOINT_LIMITS = np.tile(
    np.array([[-0.65, 0.65], [-1.0, 1.0], [-0.1, 1.8]], dtype=float),
    (2, 1, 1),
)
BIPED_JOINT_SIGNS = np.array([[1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]])
BIPED_LENGTH_M = 0.5
BIPED_INITIAL_ROOT_POSITION = np.array([0.0, 0.0, 0.6025])
BIPED_INITIAL_JOINT_POSITION = np.tile(BIPED_MORPHOLOGY_REFERENCE, (2, 1))
BIPED_ANKLE_ACTUATOR_KP = 18.0
BIPED_ANKLE_ACTUATOR_KV = 0.8
BIPED_ANKLE_ACTUATOR_FORCE_LIMIT = 3.0


def make_biped_xml(
    *, terrain: str = "flat", seed: int = 0, timestep: float = 0.001,
    actuator_kp: float = 18.0, actuator_kv: float = 0.8,
    actuator_force_limit: float = 5.0,
) -> str:
    if timestep <= 0 or actuator_kp <= 0 or actuator_kv < 0 or actuator_force_limit <= 0:
        raise ValueError("invalid timestep or actuator settings")
    root = ET.Element("mujoco", model="neuromechanics_biped")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(
        root,
        "option",
        {
            "timestep": str(timestep),
            "gravity": "0 0 -9.81",
            "integrator": "implicitfast",
            "solver": "Newton",
            "iterations": "80",
        },
    )
    default = ET.SubElement(root, "default")
    ET.SubElement(default, "joint", damping="0.12", armature="0.015", limited="true")
    ET.SubElement(
        default,
        "geom",
        {"condim": "3", "friction": "1 0.005 0.0001", "density": "0"},
    )
    worldbody = ET.SubElement(root, "worldbody")
    _terrain(worldbody, terrain, seed, BIPED_LENGTH_M)
    torso = ET.SubElement(worldbody, "body", {"name": "torso", "pos": "0 0 0.53"})
    ET.SubElement(torso, "freejoint", {"name": "root"})
    ET.SubElement(
        torso,
        "inertial",
        {"pos": "0 0 0", "mass": "4.2", "diaginertia": "0.06 0.05 0.025"},
    )
    ET.SubElement(
        torso,
        "geom",
        {
            "name": "torso_geom",
            "type": "ellipsoid",
            "size": "0.14 0.10 0.15",
            "rgba": "0.18 0.28 0.44 1",
        },
    )
    for leg in range(2):
        label = "R" if leg == 0 else "L"
        hip_offset = BIPED_HIP_OFFSETS_M[leg]
        hip = ET.SubElement(
            torso,
            "body",
            {
                "name": f"hip{label}",
                "pos": " ".join(f"{value:g}" for value in hip_offset),
            },
        )
        ET.SubElement(
            hip,
            "joint",
            {
                "name": f"{label}_HAA",
                "axis": "1 0 0",
                "range": f"{BIPED_JOINT_LIMITS[leg, 0, 0]} {BIPED_JOINT_LIMITS[leg, 0, 1]}",
            },
        )
        ET.SubElement(
            hip,
            "joint",
            {
                "name": f"{label}_HFE",
                "axis": "0 1 0",
                "range": f"{BIPED_JOINT_LIMITS[leg, 1, 0]} {BIPED_JOINT_LIMITS[leg, 1, 1]}",
            },
        )
        ET.SubElement(
            hip,
            "inertial",
            {"pos": "0 0 -0.12", "mass": "0.35", "diaginertia": "0.002 0.002 0.001"},
        )
        ET.SubElement(
            hip,
            "geom",
            {
                "name": f"thigh{label}",
                "type": "capsule",
                "fromto": f"0 0 0 0 0 {-BIPED_THIGH_LENGTH_M:g}",
                "size": "0.035",
            },
        )
        knee = ET.SubElement(
            hip,
            "body",
            {"name": f"knee{label}", "pos": f"0 0 {-BIPED_THIGH_LENGTH_M:g}"},
        )
        ET.SubElement(
            knee,
            "joint",
            {
                "name": f"{label}_KFE",
                "axis": "0 1 0",
                "range": f"{BIPED_JOINT_LIMITS[leg, 2, 0]} {BIPED_JOINT_LIMITS[leg, 2, 1]}",
            },
        )
        ET.SubElement(
            knee,
            "inertial",
            {"pos": "0 0 -0.12", "mass": "0.25", "diaginertia": "0.0015 0.0015 0.0008"},
        )
        ET.SubElement(
            knee,
            "geom",
            {
                "name": f"shin{label}",
                "type": "capsule",
                "fromto": f"0 0 0 0 0 {-BIPED_SHIN_LENGTH_M:g}",
                "size": "0.028",
            },
        )
        foot = ET.SubElement(
            knee,
            "body",
            {"name": f"foot_body{label}", "pos": f"0 0 {-BIPED_SHIN_LENGTH_M:g}"},
        )
        ET.SubElement(
            foot,
            "inertial",
            {"pos": "0.015 0 -0.015", "mass": "0.1", "diaginertia": "0.0002 0.0002 0.0002"},
        )
        ET.SubElement(
            foot,
            "geom",
            {
                "name": f"foot{label}",
                "type": "sphere",
                "pos": " ".join(f"{value:g}" for value in BIPED_FOOT_GEOM_OFFSET_M),
                "size": "0.035",
                "rgba": "0.12 0.14 0.17 1",
            },
        )

    actuators = ET.SubElement(root, "actuator")
    for names in BIPED_LEG_JOINT_NAMES:
        for joint_name in names:
            ET.SubElement(
                actuators,
                "position",
                {
                    "name": f"servo_{joint_name}",
                    "joint": joint_name,
                    "kp": str(actuator_kp),
                    "kv": str(actuator_kv),
                    "ctrlrange": "-2 2",
                    "forcerange": f"{-actuator_force_limit} {actuator_force_limit}",
                    "forcelimited": "true",
                },
            )
    initial_qpos = [*BIPED_INITIAL_ROOT_POSITION, 1, 0, 0, 0]
    initial_qpos.extend(BIPED_INITIAL_JOINT_POSITION.reshape(-1))
    keyframe = ET.SubElement(root, "keyframe")
    ET.SubElement(keyframe, "key", {"name": "standing", "qpos": " ".join(map(str, initial_qpos))})
    return ET.tostring(root, encoding="unicode")


def make_biped_model(
    *, terrain: str = "flat", seed: int = 0, timestep: float = 0.001,
    actuator_kp: float = 18.0, actuator_kv: float = 0.8,
    actuator_force_limit: float = 5.0,
) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(
        make_biped_xml(
            terrain=terrain, seed=seed, timestep=timestep,
            actuator_kp=actuator_kp, actuator_kv=actuator_kv,
            actuator_force_limit=actuator_force_limit,
        )
    )


def biped_adapter() -> MorphologyAdapter:
    return MorphologyAdapter(
        name="biped",
        model_version="generated-biped-v3",
        root_joint_name="root",
        leg_joint_names=BIPED_LEG_JOINT_NAMES,
        actuator_names=tuple(
            tuple(f"servo_{joint}" for joint in names)
            for names in BIPED_LEG_JOINT_NAMES
        ),
        foot_geom_names=tuple((name,) for name in BIPED_FOOT_GEOM_NAMES),
        controller_leg_indices=BIPED_CONTROLLER_LEG_INDICES,
        joint_limits=BIPED_JOINT_LIMITS.copy(),
        joint_signs=BIPED_JOINT_SIGNS.copy(),
        controller_reference=BIPED_CONTROLLER_REFERENCE.copy(),
        morphology_reference=BIPED_MORPHOLOGY_REFERENCE.copy(),
        characteristic_length_m=BIPED_LENGTH_M,
        initial_root_position=BIPED_INITIAL_ROOT_POSITION.copy(),
        initial_joint_position=BIPED_INITIAL_JOINT_POSITION.copy(),
        actuator_kp=18.0,
        actuator_kv=0.8,
        actuator_force_limit=5.0,
    )


def _flat_foot_biped_root(
    *, terrain: str, seed: int, timestep: float,
) -> tuple[ET.Element, np.ndarray, np.ndarray]:
    root = ET.fromstring(make_biped_xml(terrain=terrain, seed=seed, timestep=timestep))
    for label in ("R", "L"):
        foot = root.find(f".//geom[@name='foot{label}']")
        inertial = root.find(f".//body[@name='foot_body{label}']/inertial")
        if foot is None or inertial is None:
            raise ValueError(f"biped is missing foot geometry or inertia for {label}")
        foot.set("type", "box")
        foot.set("pos", "0.025 0 -0.015")
        foot.set("size", " ".join(f"{value:g}" for value in BIPED_FOOT_HALF_SIZE_M))
        inertial.set("pos", "0.025 0 -0.015")
        inertial.set("diaginertia", "0.0000641333333333 0.000151633333333 0.000194166666667")

    initial_position = np.array([0.0, 0.0, 0.593])
    initial_joints = np.zeros((2, 3))
    key = root.find("./keyframe/key")
    if key is None:
        raise ValueError("biped is missing its initial keyframe")
    qpos = [*initial_position, 1, 0, 0, 0, *initial_joints.reshape(-1)]
    key.set("qpos", " ".join(map(str, qpos)))
    return root, initial_position, initial_joints


def make_flat_foot_standing_biped(
    *, terrain: str = "flat", seed: int = 0, timestep: float = 0.001,
) -> tuple[mujoco.MjModel, MorphologyAdapter]:
    """Build an experimental flat-foot model; stable walking is not established."""
    root, initial_position, initial_joints = _flat_foot_biped_root(
        terrain=terrain, seed=seed, timestep=timestep,
    )
    adapter = replace(
        biped_adapter(),
        model_version="experimental-flat-foot-standing-biped-v1",
        morphology_reference=np.zeros(3),
        initial_root_position=initial_position,
        initial_joint_position=initial_joints,
    )
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode")), adapter


def make_articulated_ankle_biped(
    *, terrain: str = "flat", seed: int = 0, timestep: float = 0.001,
) -> tuple[mujoco.MjModel, MorphologyAdapter]:
    """Build an experimental flat-foot biped with actuated ankle roll and pitch."""
    root, initial_position, initial_joints = _flat_foot_biped_root(
        terrain=terrain, seed=seed, timestep=timestep,
    )
    ankle_actuator_names = []
    for label in ("R", "L"):
        knee = root.find(f".//body[@name='knee{label}']")
        foot = root.find(f".//body[@name='foot_body{label}']")
        if knee is None or foot is None or foot not in knee:
            raise ValueError(f"biped is missing the foot body for {label}")
        knee.remove(foot)
        ankle_roll = ET.SubElement(
            knee,
            "body",
            {"name": f"ankle_roll_body{label}", "pos": foot.get("pos", "0 0 -0.25")},
        )
        ET.SubElement(
            ankle_roll,
            "joint",
            {
                "name": f"{label}_ANKLE_ROLL",
                "axis": "1 0 0",
                "range": "-0.45 0.45",
            },
        )
        ET.SubElement(
            ankle_roll,
            "inertial",
            {
                "pos": "0 0 0",
                "mass": "0.01",
                "diaginertia": "0.00001 0.00001 0.00001",
            },
        )
        foot.set("pos", "0 0 0")
        foot.insert(
            0,
            ET.Element(
                "joint",
                {
                    "name": f"{label}_ANKLE_PITCH",
                    "axis": "0 1 0",
                    "range": "-0.55 0.55",
                },
            ),
        )
        ankle_roll.append(foot)
        ankle_actuator_names.append(
            (f"servo_{label}_ANKLE_ROLL", f"servo_{label}_ANKLE_PITCH")
        )

    actuator = root.find("./actuator")
    if actuator is None:
        raise ValueError("biped is missing its actuator section")
    for label, leg_names in zip(("R", "L"), ankle_actuator_names):
        joint_names = (f"{label}_ANKLE_ROLL", f"{label}_ANKLE_PITCH")
        for actuator_name, joint_name in zip(leg_names, joint_names):
            ET.SubElement(
                actuator,
                "position",
                {
                    "name": actuator_name,
                    "joint": joint_name,
                    "kp": str(BIPED_ANKLE_ACTUATOR_KP),
                    "kv": str(BIPED_ANKLE_ACTUATOR_KV),
                    "ctrlrange": "-0.5 0.5",
                    "forcerange": (
                        f"{-BIPED_ANKLE_ACTUATOR_FORCE_LIMIT} "
                        f"{BIPED_ANKLE_ACTUATOR_FORCE_LIMIT}"
                    ),
                    "forcelimited": "true",
                },
            )

    key = root.find("./keyframe/key")
    if key is None:
        raise ValueError("biped is missing its initial keyframe")
    key.set("qpos", f"{key.get('qpos', '')} 0 0 0 0")
    adapter = replace(
        biped_adapter(),
        model_version="experimental-flat-foot-articulated-ankle-biped-v2",
        morphology_reference=np.zeros(3),
        initial_root_position=initial_position,
        initial_joint_position=initial_joints,
        ankle_actuator_names=tuple(ankle_actuator_names),
        ankle_actuator_kp=BIPED_ANKLE_ACTUATOR_KP,
        ankle_actuator_kv=BIPED_ANKLE_ACTUATOR_KV,
        ankle_actuator_force_limit=BIPED_ANKLE_ACTUATOR_FORCE_LIMIT,
    )
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode")), adapter
