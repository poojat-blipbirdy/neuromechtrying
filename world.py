from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

JOINT_NAMES = tuple(
    f"{joint}{leg}"
    for joint in ("BC", "CF", "FT")
    for leg in range(6)
)
LEG_JOINT_NAMES = tuple(
    tuple(f"{joint}{leg}" for joint in ("BC", "CF", "FT"))
    for leg in range(6)
)
FOOT_GEOM_NAMES = tuple(f"foot{leg}" for leg in range(6))
INITIAL_JOINT_POSITION = np.tile(np.array([0.0, 0.60, 1.17]), (6, 1))
JOINT_LIMITS = np.array(
    [
        [-1.9, 1.9],
        [-0.5, 2.25],
        [0.05, 2.4],
    ],
    dtype=float,
)
MOTOR_SIGN = np.ones((6, 3), dtype=float)
MOTOR_SIGN[3:, 0] = -1.0


def _terrain(
    worldbody: ET.Element,
    terrain: str,
    seed: int,
    characteristic_length_m: float = 0.26,
) -> None:
    if terrain not in {
        "flat", "ramp", "steps", "rough", "randomized", "randomized_steps"
    }:
        raise ValueError(f"unsupported terrain: {terrain}")
    if terrain == "flat":
        ET.SubElement(
            worldbody, "geom",
            name="ground", type="plane", pos="0 0 0", size="20 4 0.1",
            friction="1.0 0.005 0.0001", rgba="0.35 0.4 0.35 1",
        )
    elif terrain == "ramp":
        ET.SubElement(
            worldbody, "geom",
            name="ground", type="plane", pos="0 0 0", size="20 4 0.1",
            friction="1.0 0.005 0.0001", rgba="0.35 0.4 0.35 1",
        )
        for segment in range(16):
            height = 0.0165 * (segment + 1)
            ET.SubElement(
                worldbody, "geom",
                name=f"ramp{segment}", type="box",
                pos=f"{0.075 + segment * 0.15} 0 {height - 0.02}",
                size="0.076 1.2 0.02",
                friction="1.0 0.005 0.0001",
                rgba="0.55 0.48 0.36 1",
            )
    elif terrain == "steps":
        ET.SubElement(
            worldbody, "geom",
            name="ground", type="plane", pos="0 0 0", size="20 4 0.1",
            friction="1.0 0.005 0.0001", rgba="0.35 0.4 0.35 1",
        )
        for step in range(5):
            height = 0.03 * (step + 1)
            ET.SubElement(
                worldbody, "geom",
                name=f"step{step}", type="box",
                pos=f"{0.42 + step * 0.32} 0 {height / 2}",
                size=f"0.16 0.8 {height / 2}",
                friction="1.0 0.005 0.0001",
                rgba="0.55 0.48 0.36 1",
            )
    else:
        ET.SubElement(
            worldbody, "geom",
            name="ground", type="plane", pos="0 0 0", size="20 4 0.1",
            friction="1.0 0.005 0.0001", rgba="0.35 0.4 0.35 1",
        )
        rng = np.random.default_rng(seed)
        if terrain == "randomized_steps":
            step_width = 0.75 * characteristic_length_m
            height_step = 0.06 * characteristic_length_m
            x_start = 0.25
            y_half_width = 2.0 * characteristic_length_m
            step_count = int(np.ceil(7.5 / step_width))
            maximum_level = 4
            levels = np.zeros(step_count, dtype=int)
            for step in range(1, step_count):
                previous = int(levels[step - 1])
                levels[step] = rng.integers(
                    max(0, previous - 1),
                    min(maximum_level, previous + 1) + 1,
                )
            for step, level in enumerate(levels):
                if level == 0:
                    continue
                height = int(level) * height_step
                center_x = x_start + (step + 0.5) * step_width
                ET.SubElement(
                    worldbody,
                    "geom",
                    name=f"stepgrid_{step}",
                    type="box",
                    pos=f"{center_x:.5f} 0 {height / 2:.5f}",
                    size=(
                        f"{step_width / 2:.5f} {y_half_width:.5f} "
                        f"{height / 2:.5f}"
                    ),
                    friction="1.0 0.005 0.0001",
                    rgba="0.55 0.48 0.36 1",
                )
            return

        cell_x = 0.5 * characteristic_length_m
        cell_y = 0.5 * characteristic_length_m
        height_step = 0.06 * characteristic_length_m
        x_start = 0.25
        y_start = -2.0 * characteristic_length_m
        x_cells = int(np.ceil(7.5 / cell_x))
        y_cells = int(np.ceil(4.0 * characteristic_length_m / cell_y))
        maximum_level = 4 if terrain == "rough" else 3
        levels = np.zeros((x_cells, y_cells), dtype=int)
        levels[0, 0] = rng.integers(0, maximum_level + 1)
        for column in range(1, y_cells):
            low = max(0, levels[0, column - 1] - 1)
            high = min(maximum_level, levels[0, column - 1] + 1)
            levels[0, column] = rng.integers(low, high + 1)
        for row in range(1, x_cells):
            for column in range(y_cells):
                low = max(0, levels[row - 1, column] - 1)
                high = min(maximum_level, levels[row - 1, column] + 1)
                if column:
                    low = max(low, levels[row, column - 1] - 1)
                    high = min(high, levels[row, column - 1] + 1)
                levels[row, column] = rng.integers(low, high + 1)

        for row in range(x_cells):
            for column in range(y_cells):
                level = int(levels[row, column])
                if level == 0:
                    continue
                height = level * height_step
                x = x_start + (row + 0.5) * cell_x
                y = y_start + (column + 0.5) * cell_y
                ET.SubElement(
                    worldbody,
                    "geom",
                    name=f"rough_{row}_{column}",
                    type="box",
                    pos=f"{x:.5f} {y:.5f} {height / 2:.5f}",
                    size=f"{cell_x / 2:.5f} {cell_y / 2:.5f} {height / 2:.5f}",
                    friction="1.0 0.005 0.0001",
                    rgba="0.55 0.48 0.36 1",
                )


def make_hexapod_xml(
    *, terrain: str = "flat", seed: int = 0, timestep: float = 0.001,
    actuator_kp: float = 24.0, actuator_kv: float = 1.5,
    actuator_force_limit: float = 6.0,
) -> str:
    if timestep <= 0 or actuator_kp <= 0 or actuator_kv < 0:
        raise ValueError("invalid timestep or actuator gains")
    root = ET.Element("mujoco", model="morf_like_hexapod")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(
        root, "option", timestep=str(timestep), gravity="0 0 -9.81",
        integrator="implicitfast", solver="Newton", iterations="80", impratio="3",
    )
    ET.SubElement(root, "size", njmax="2000", nconmax="600")
    default = ET.SubElement(root, "default")
    ET.SubElement(
        default, "joint", damping="0.08", armature="0.01",
        limited="true",
    )
    ET.SubElement(
        default, "geom", condim="3", friction="1.0 0.005 0.0001",
        density="0", contype="1", conaffinity="1",
    )

    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(
        worldbody, "light", name="key", pos="0 -2 4",
        dir="0 0.4 -1", diffuse="0.8 0.8 0.8",
    )
    _terrain(worldbody, terrain, seed, characteristic_length_m=0.26)

    base = ET.SubElement(worldbody, "body", name="base", pos="-0.12 0 0.18")
    ET.SubElement(base, "freejoint", name="root")
    ET.SubElement(
        base, "inertial", pos="0 0 0", mass="2.2",
        diaginertia="0.018 0.035 0.045",
    )
    ET.SubElement(
        base, "geom", name="body", type="ellipsoid", size="0.17 0.105 0.045",
        rgba="0.16 0.25 0.42 1",
    )

    hip_positions = (
        (0.14, 0.085), (0.0, 0.105), (-0.14, 0.085),
        (0.14, -0.085), (0.0, -0.105), (-0.14, -0.085),
    )
    for leg, (x, y) in enumerate(hip_positions):
        yaw = math.atan2(y, x)
        side = 1.0 if y > 0 else -1.0
        coxa = ET.SubElement(
            base, "body", name=f"coxa{leg}", pos=f"{x} {y} 0",
            euler=f"0 0 {yaw}",
        )
        ET.SubElement(
            coxa, "joint", name=f"BC{leg}", axis="0 0 1",
            range=f"{JOINT_LIMITS[0, 0]} {JOINT_LIMITS[0, 1]}",
        )
        ET.SubElement(
            coxa, "inertial", pos="0.03 0 0", mass="0.05",
            diaginertia="0.00012 0.00012 0.00012",
        )
        ET.SubElement(
            coxa, "geom", name=f"coxa_geom{leg}", type="capsule",
            fromto="0 0 0 0.06 0 0", size="0.014",
            rgba="0.45 0.5 0.58 1",
        )

        femur = ET.SubElement(coxa, "body", name=f"femur{leg}", pos="0.06 0 0")
        ET.SubElement(
            femur, "joint", name=f"CF{leg}", axis="0 1 0",
            range=f"{JOINT_LIMITS[1, 0]} {JOINT_LIMITS[1, 1]}",
        )
        ET.SubElement(
            femur, "inertial", pos="0.045 0 0", mass="0.12",
            diaginertia="0.00035 0.00035 0.00035",
        )
        ET.SubElement(
            femur, "geom", name=f"femur_geom{leg}", type="capsule",
            fromto="0 0 0 0.09 0 0", size="0.018",
            rgba="0.7 0.48 0.22 1",
        )

        tibia = ET.SubElement(femur, "body", name=f"tibia{leg}", pos="0.09 0 0")
        ET.SubElement(
            tibia, "joint", name=f"FT{leg}", axis="0 1 0",
            range=f"{JOINT_LIMITS[2, 0]} {JOINT_LIMITS[2, 1]}",
        )
        ET.SubElement(
            tibia, "inertial", pos="0.055 0 0", mass="0.09",
            diaginertia="0.00022 0.00022 0.00022",
        )
        ET.SubElement(
            tibia, "geom", name=f"tibia_geom{leg}", type="capsule",
            fromto="0 0 0 0.11 0 0", size="0.014",
            rgba="0.32 0.36 0.42 1",
        )
        ET.SubElement(
            tibia, "geom", name=f"foot{leg}", type="sphere",
            pos=f"0.11 {side * 0.006} 0", size="0.024",
            rgba="0.16 0.18 0.2 1",
        )

    actuator = ET.SubElement(root, "actuator")
    for leg in range(6):
        for joint, limits in zip(("BC", "CF", "FT"), JOINT_LIMITS):
            ET.SubElement(
                actuator, "position", name=f"servo_{joint}{leg}",
                joint=f"{joint}{leg}", kp=str(actuator_kp),
                kv=str(actuator_kv),
                ctrlrange=f"{limits[0]} {limits[1]}",
                forcerange=f"{-actuator_force_limit} {actuator_force_limit}",
                forcelimited="true",
            )

    keyframe = ET.SubElement(root, "keyframe")
    initial = [-0.12, 0, 0.18, 1, 0, 0, 0]
    initial.extend(INITIAL_JOINT_POSITION.reshape(-1).tolist())
    ET.SubElement(
        keyframe, "key", name="standing", qpos=" ".join(map(str, initial))
    )
    return ET.tostring(root, encoding="unicode")


def make_hexapod_model(
    *, terrain: str = "flat", seed: int = 0, timestep: float = 0.001,
    actuator_kp: float = 24.0, actuator_kv: float = 1.5,
    actuator_force_limit: float = 6.0,
) -> mujoco.MjModel:
    xml = make_hexapod_xml(
        terrain=terrain, seed=seed, timestep=timestep,
        actuator_kp=actuator_kp, actuator_kv=actuator_kv,
        actuator_force_limit=actuator_force_limit,
    )
    return mujoco.MjModel.from_xml_string(xml)
