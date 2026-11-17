from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np

from .controllers import (
    CONTACT_TERRAIN_SENSORY_PROTOCOL,
    CONTACT_TERRAIN_PROTOCOL,
    LEGACY_SENSORY_PROTOCOL,
    SENSORY_PROTOCOLS,
    VISION_CONTACT_PROTOCOL,
    Observation,
)
from .morphology import MorphologyAdapter, hexapod_adapter

GRAVITY_M_S2 = 9.81
STRAIGHTNESS_LIMIT_PER_LEG_LENGTH = 0.25
SPEED_WINDOW_DURATION_S = 0.5
BIPED_PITCH_REFLEX_KP = 1.0
BIPED_PITCH_REFLEX_KD = 0.1
BIPED_ANKLE_BALANCE_PROTOCOL = "contact-gated-trunk-angle-rate-v2"
BIPED_ANKLE_ROLL_REFLEX_KP = 0.35
BIPED_ANKLE_ROLL_REFLEX_KD = 0.08
BIPED_ANKLE_PITCH_REFLEX_KP = 0.65
BIPED_ANKLE_PITCH_REFLEX_KD = 0.12
QUADRUPED_PITCH_REFLEX_KP = 1.0
QUADRUPED_PITCH_REFLEX_KD = 0.1
QUADRUPED_ROLL_REFLEX_KP = -1.0
QUADRUPED_ROLL_REFLEX_KD = -0.1
BIPED_BALANCE_PROTOCOL_V1 = "biped-support-gate-v1"
BIPED_BALANCE_PROTOCOL = "biped-support-gate-v2"
NO_BALANCE_PROTOCOL = "none"
BALANCE_PROTOCOLS = (NO_BALANCE_PROTOCOL, BIPED_BALANCE_PROTOCOL_V1, BIPED_BALANCE_PROTOCOL)


def _biped_support_gate(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    morphology: MorphologyAdapter,
    physical_target: np.ndarray,
    qpos_addresses: np.ndarray,
    foot_geom_ids: tuple[set[int], ...],
    ground_geom_ids: set[int],
    root_body_id: int,
    scratch: mujoco.MjData,
) -> np.ndarray:
    if morphology.name != "biped" or morphology.leg_count != 2:
        raise ValueError("biped support gate requires a two-legged biped")
    if any(len(ids) != 1 for ids in foot_geom_ids):
        raise ValueError("biped support gate requires one geom per foot")
    foot_ids = [next(iter(ids)) for ids in foot_geom_ids]
    if any(model.geom_type[foot_id] != mujoco.mjtGeom.mjGEOM_BOX for foot_id in foot_ids):
        raise ValueError("biped support gate requires box foot geoms")
    contacts = _foot_ground_contacts(data, foot_geom_ids, ground_geom_ids)
    desired_lift = np.zeros(2)
    for leg, foot_id in enumerate(foot_ids):
        scratch.qpos[:] = data.qpos
        scratch.qpos[qpos_addresses[leg]] = physical_target[leg]
        mujoco.mj_kinematics(model, scratch)
        desired_lift[leg] = scratch.geom_xpos[foot_id, 2] - data.geom_xpos[foot_id, 2]

    blocked = np.zeros(2, dtype=bool)
    if not np.any(contacts):
        return blocked
    mujoco.mj_subtreeVel(model, data)
    center = data.subtree_com[root_body_id]
    velocity = data.subtree_linvel[root_body_id]
    for leg in range(2):
        other = 1 - leg
        if not contacts[leg] or desired_lift[leg] <= 0.004 * morphology.characteristic_length_m:
            continue
        foot_id = foot_ids[other]
        rotation = data.geom_xmat[foot_id].reshape(3, 3)
        center_foot = data.geom_xpos[foot_id] - rotation[:, 2] * model.geom_size[foot_id, 2]
        height = max(float(center[2] - center_foot[2]), 0.05 * morphology.characteristic_length_m)
        capture = center[:2] + velocity[:2] * np.sqrt(height / GRAVITY_M_S2)
        radius = (
            0.8 * min(model.geom_size[foot_id, :2])
            * np.linalg.svd(rotation[:2, :2], compute_uv=False)[-1]
        )
        safe = bool(
            contacts[other] and rotation[2, 2] > 0.5
            and np.linalg.norm(capture - center_foot[:2]) <= radius
        )
        if not safe:
            blocked[leg] = True
            current = data.qpos[qpos_addresses[leg]]
            desired = physical_target[leg].copy()
            low, high = 0.0, 1.0
            for _ in range(6):
                fraction = (low + high) / 2
                scratch.qpos[:] = data.qpos
                scratch.qpos[qpos_addresses[leg]] = current + fraction * (desired - current)
                mujoco.mj_kinematics(model, scratch)
                if scratch.geom_xpos[foot_ids[leg], 2] - data.geom_xpos[foot_ids[leg], 2] <= 0.004 * morphology.characteristic_length_m:
                    low = fraction
                else:
                    high = fraction
            physical_target[leg] = current + low * (desired - current)

    if np.all(contacts) and np.any(blocked):
        swing = int(np.argmax(np.where(blocked, desired_lift, -np.inf)))
        stance_id = foot_ids[1 - swing]
        height = max(float(center[2] - data.geom_xpos[stance_id, 2]), 0.05 * morphology.characteristic_length_m)
        capture_y = center[1] + velocity[1] * np.sqrt(height / GRAVITY_M_S2)
        error = float(data.geom_xpos[stance_id, 1] - capture_y)
        physical_target[:, 0] -= 0.25 * np.clip(
            error / morphology.characteristic_length_m, -0.15, 0.15,
        )
    return blocked


def _apply_postural_reflex(
    target: np.ndarray,
    observation: Observation,
    morphology: MorphologyAdapter,
) -> None:
    if morphology.name == "biped":
        correction = (
            BIPED_PITCH_REFLEX_KP * observation.roll_pitch[1]
            + BIPED_PITCH_REFLEX_KD * observation.angular_velocity[1]
        )
        for controller_leg in morphology.controller_leg_indices:
            target[controller_leg, 1] += correction
    elif morphology.name == "quadruped":
        pitch_correction = (
            QUADRUPED_PITCH_REFLEX_KP * observation.roll_pitch[1]
            + QUADRUPED_PITCH_REFLEX_KD * observation.angular_velocity[1]
        )
        roll_correction = (
            QUADRUPED_ROLL_REFLEX_KP * observation.roll_pitch[0]
            + QUADRUPED_ROLL_REFLEX_KD * observation.angular_velocity[0]
        )
        for controller_leg in (0, 3):
            target[controller_leg, 1] += pitch_correction
        for controller_leg in (5, 2):
            target[controller_leg, 1] -= pitch_correction
        for controller_leg in (0, 5):
            target[controller_leg, 0] += roll_correction
        for controller_leg in (3, 2):
            target[controller_leg, 0] -= roll_correction


def _ankle_balance_targets(
    observation: Observation,
    morphology: MorphologyAdapter,
    *,
    roll_reference_rad: float = 0.0,
) -> np.ndarray:
    if not morphology.ankle_actuator_names:
        return np.empty((0, 2), dtype=float)
    if morphology.name != "biped" or len(morphology.ankle_actuator_names) != morphology.leg_count:
        raise ValueError("ankle balance feedback requires ankle actuators on every biped leg")
    targets = np.zeros((morphology.leg_count, 2), dtype=float)
    for leg, controller_leg in enumerate(morphology.controller_leg_indices):
        if not observation.foot_contact[controller_leg]:
            continue
        targets[leg] = (
            -BIPED_ANKLE_ROLL_REFLEX_KP
            * (observation.roll_pitch[0] - roll_reference_rad)
            - BIPED_ANKLE_ROLL_REFLEX_KD * observation.angular_velocity[0],
            BIPED_ANKLE_PITCH_REFLEX_KP * observation.roll_pitch[1]
            + BIPED_ANKLE_PITCH_REFLEX_KD * observation.angular_velocity[1],
        )
    return targets


def _joint_addresses(
    model: mujoco.MjModel, morphology: MorphologyAdapter
) -> tuple[np.ndarray, np.ndarray]:
    qpos_addresses = np.empty((morphology.leg_count, 3), dtype=int)
    dof_addresses = np.empty((morphology.leg_count, 3), dtype=int)
    for leg, names in enumerate(morphology.leg_joint_names):
        for index, name in enumerate(names):
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id < 0:
                raise ValueError(f"model is missing required joint {name}")
            qpos_addresses[leg, index] = model.jnt_qposadr[joint_id]
            dof_addresses[leg, index] = model.jnt_dofadr[joint_id]
    return qpos_addresses, dof_addresses


def _foot_sensors(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    foot_geom_ids: tuple[set[int], ...],
    ground_geom_ids: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    contacts = np.zeros(len(foot_geom_ids), dtype=bool)
    normal_force = np.zeros(len(foot_geom_ids), dtype=float)
    geom_to_leg = {
        geom_id: leg
        for leg, geom_ids in enumerate(foot_geom_ids)
        for geom_id in geom_ids
    }
    for contact_index in range(data.ncon):
        contact = data.contact[contact_index]
        if ground_geom_ids is not None and not (
            contact.geom1 in ground_geom_ids or contact.geom2 in ground_geom_ids
        ):
            continue
        for geom_id in (contact.geom1, contact.geom2):
            if geom_id in geom_to_leg:
                leg = geom_to_leg[geom_id]
                contacts[leg] = True
                wrench = np.zeros(6, dtype=float)
                mujoco.mj_contactForce(model, data, contact_index, wrench)
                normal_force[leg] += max(float(wrench[0]), 0.0)
    return contacts, normal_force


def _foot_ground_contacts(
    data: mujoco.MjData,
    foot_geom_ids: tuple[set[int], ...],
    ground_geom_ids: set[int],
) -> np.ndarray:
    contacts = np.zeros(len(foot_geom_ids), dtype=bool)
    for index in range(data.ncon):
        contact = data.contact[index]
        for leg, feet in enumerate(foot_geom_ids):
            contacts[leg] |= (
                contact.geom1 in feet and contact.geom2 in ground_geom_ids
            ) or (
                contact.geom2 in feet and contact.geom1 in ground_geom_ids
            )
    return contacts


def _foot_ground_slip(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    foot_geom_ids: tuple[set[int], ...],
    ground_geom_ids: set[int],
) -> tuple[np.ndarray, np.ndarray]:
    geom_to_leg = {
        geom_id: leg
        for leg, ids in enumerate(foot_geom_ids)
        for geom_id in ids
    }
    speeds = np.zeros(len(foot_geom_ids))
    loaded = np.zeros(len(foot_geom_ids), dtype=bool)
    for index in range(data.ncon):
        contact = data.contact[index]
        if contact.geom1 in geom_to_leg and contact.geom2 in ground_geom_ids:
            foot = contact.geom1
        elif contact.geom2 in geom_to_leg and contact.geom1 in ground_geom_ids:
            foot = contact.geom2
        else:
            continue
        wrench = np.zeros(6)
        mujoco.mj_contactForce(model, data, index, wrench)
        if wrench[0] <= 0:
            continue
        leg = geom_to_leg[foot]
        body = int(model.geom_bodyid[foot])
        velocity = np.empty(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
        point_velocity = velocity[3:] + np.cross(
            velocity[:3], contact.pos - data.xipos[body]
        )
        normal = contact.frame[:3]
        tangential = point_velocity - normal * np.dot(point_velocity, normal)
        speeds[leg] = max(speeds[leg], float(np.linalg.norm(tangential)))
        loaded[leg] = True
    return speeds, loaded


def _walking_step_metrics(
    foot_positions: np.ndarray,
    contacts: np.ndarray,
    clearances: np.ndarray,
    controller_dt: float,
    minimum_clearance: float,
) -> dict[str, Any]:
    window = max(1, round(0.05 / controller_dt))
    binned_contacts = np.array([
        np.mean(contacts[start:start + window], axis=0) >= 0.5
        for start in range(0, len(contacts), window)
    ])
    positions = foot_positions[::window]
    if clearances.shape != binned_contacts.shape or positions.shape[:2] != binned_contacts.shape:
        raise ValueError("walking traces have inconsistent shapes")
    forward_counts = []
    nonforward_counts = []
    minimum_distances = []
    for leg in range(contacts.shape[1]):
        distances = []
        start = None
        for index in range(1, len(binned_contacts)):
            previous, current = binned_contacts[index - 1:index + 1, leg]
            if previous and not current:
                start = index
            elif not previous and current and start is not None:
                if index - start >= 2 and np.max(clearances[start:index + 1, leg]) >= minimum_clearance:
                    distances.append(float(positions[index, leg, 0] - positions[start, leg, 0]))
                start = None
        forward_counts.append(sum(distance > 0 for distance in distances))
        nonforward_counts.append(sum(distance <= 0 for distance in distances))
        minimum_distances.append(min(distances) if distances else None)
    return {
        "forward_swing_count_per_foot": forward_counts,
        "nonforward_swing_count_per_foot": nonforward_counts,
        "minimum_swing_forward_displacement_m_per_foot": minimum_distances,
    }


def gait_metrics(
    contacts: np.ndarray, morphology_name: str, controller_dt: float,
    valid_samples: np.ndarray | None = None,
    gait_groups: tuple[tuple[int, ...], ...] | None = None,
) -> dict[str, Any]:
    default_groups = {
        "hexapod": ((0, 2, 4), (1, 3, 5)),
        "quadruped": ((0, 3), (1, 2)),
        "biped": ((0,), (1,)),
    }
    if morphology_name not in default_groups or controller_dt <= 0:
        raise ValueError("unsupported morphology or invalid controller timestep")
    contacts = np.asarray(contacts, dtype=bool)
    groups = default_groups[morphology_name] if gait_groups is None else gait_groups
    flattened_groups = tuple(leg for group in groups for leg in group)
    if (
        not groups
        or any(not group for group in groups)
        or contacts.ndim != 2
        or contacts.shape[0] == 0
        or contacts.shape[1] != len(flattened_groups)
        or tuple(sorted(flattened_groups)) != tuple(range(contacts.shape[1]))
    ):
        raise ValueError("ground contact trace does not match morphology")
    window = max(1, round(0.05 / controller_dt))
    if valid_samples is not None:
        valid_samples = np.asarray(valid_samples, dtype=bool)
        if valid_samples.shape != (contacts.shape[0],):
            raise ValueError("validity trace does not match contact trace")
    smoothed = np.array([
        np.mean(contacts[start:start + window], axis=0) >= 0.5
        for start in range(0, len(contacts), window)
    ])
    valid_bins = (
        np.ones(len(smoothed), dtype=bool) if valid_samples is None else
        np.array([
            np.all(valid_samples[start:start + window])
            for start in range(0, len(contacts), window)
        ])
    )
    group_stance = np.column_stack(
        [np.all(smoothed[:, group], axis=1) for group in groups]
    )
    group_swing = np.column_stack(
        [np.all(~smoothed[:, group], axis=1) for group in groups]
    )
    if len(groups) == 2:
        coordination_bins = (
            (group_stance[:, 0] & group_swing[:, 1])
            | (group_swing[:, 0] & group_stance[:, 1])
        )
    else:
        synchronized_groups = np.all(group_stance | group_swing, axis=1)
        one_swinging_group = np.sum(group_swing, axis=1) == 1
        coordination_bins = synchronized_groups & one_swinging_group
    coordination = float(np.mean(coordination_bins & valid_bins))
    valid_transitions = (valid_bins[:-1] & valid_bins[1:])[:, None]
    touchdowns = np.count_nonzero(~smoothed[:-1] & smoothed[1:] & valid_transitions, axis=0)
    liftoffs = np.count_nonzero(smoothed[:-1] & ~smoothed[1:] & valid_transitions, axis=0)
    stepped = bool(np.all(touchdowns >= 1) and np.all(liftoffs >= 1))
    return {
        "gait_coordination_fraction": coordination,
        "ground_touchdowns_per_foot": touchdowns.tolist(),
        "ground_liftoffs_per_foot": liftoffs.tolist(),
        "gait_constraint_satisfied": bool(stepped and coordination >= 0.6),
    }


def _visual_terrain_proximity(
    model: mujoco.MjModel, data: mujoco.MjData,
    root_qpos_address: int, characteristic_length_m: float,
) -> float:
    rotation = np.empty(9, dtype=float)
    mujoco.mju_quat2Mat(rotation, data.qpos[root_qpos_address + 3:root_qpos_address + 7])
    rotation = rotation.reshape(3, 3)
    origin = data.qpos[root_qpos_address:root_qpos_address + 3].copy()
    mask = np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8)
    geom_id = np.empty(1, dtype=np.int32)
    max_range = 2.5 * characteristic_length_m
    proximity = 0.0
    for lateral in (-0.3, 0.0, 0.3):
        direction = rotation @ np.array([1.0, lateral, -0.4])
        direction /= np.linalg.norm(direction)
        distance = mujoco.mj_ray(model, data, origin, direction, mask, True, -1, geom_id)
        if 0 <= distance <= max_range:
            proximity = max(proximity, 1.0 - distance / max_range)
    return float(proximity)


def _foot_ground_clearances(
    model: mujoco.MjModel, data: mujoco.MjData,
    foot_geom_ids: tuple[set[int], ...], characteristic_length_m: float,
) -> np.ndarray:
    mask = np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8)
    geom_id = np.empty(1, dtype=np.int32)
    clearances = []
    for foot in foot_geom_ids:
        if len(foot) != 1:
            raise ValueError("clearance measurement requires one geom per foot")
        foot_id = next(iter(foot))
        if model.geom_type[foot_id] == mujoco.mjtGeom.mjGEOM_BOX:
            ground_ids = np.flatnonzero((model.geom_bodyid == 0) & (model.geom_group == 2))
            if not len(ground_ids):
                raise ValueError("no ground geometry for foot clearance measurement")
            distance = 2.0 * characteristic_length_m
            for ground_id in ground_ids:
                distance = min(
                    distance,
                    mujoco.mj_geomDistance(
                        model, data, foot_id, int(ground_id), distance, None,
                    ),
                )
                if distance <= 0:
                    break
            clearances.append(float(max(0.0, distance)))
            continue
        if model.geom_type[foot_id] != mujoco.mjtGeom.mjGEOM_SPHERE:
            raise ValueError("clearance measurement requires spherical or box foot geoms")
        center = data.geom_xpos[foot_id]
        origin = center + np.array([0.0, 0.0, 2.0 * characteristic_length_m])
        distance = mujoco.mj_ray(
            model, data, origin, np.array([0.0, 0.0, -1.0]),
            mask, True, -1, geom_id,
        )
        if distance < 0:
            raise ValueError("no ground below a foot for clearance measurement")
        ground_height = origin[2] - distance
        clearances.append(float(max(0.0, center[2] - model.geom_size[foot_id, 0] - ground_height)))
    return np.asarray(clearances)


def _maximum_unsupported_foot_clearance(
    clearances: np.ndarray, foot_contacts: np.ndarray, body_contacts: np.ndarray,
) -> np.ndarray:
    if (
        clearances.ndim != 2 or clearances.shape[0] == 0
        or foot_contacts.shape != clearances.shape
        or body_contacts.shape != (clearances.shape[0],)
    ):
        raise ValueError("clearance and contact traces must have matching shapes")
    swing = ~foot_contacts & ~body_contacts[:, None]
    return np.max(np.where(swing, clearances, 0.0), axis=0)


def _apply_shared_sensory_feedback(
    target: np.ndarray, observation: Observation, morphology: MorphologyAdapter
) -> None:
    support_scale = observation.body_mass_kg * GRAVITY_M_S2 / morphology.leg_count
    for leg in morphology.controller_leg_indices:
        load = min(observation.foot_contact_force[leg] / support_scale, 2.0)
        target[leg, 2] += (
            0.08 * observation.terrain_ahead * (not observation.foot_contact[leg])
            - 0.03 * load
        )


def _terrain_geom_ids(model: mujoco.MjModel) -> set[int]:
    terrain_ids = set()
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if name.startswith(("ramp", "step", "rough")):
            terrain_ids.add(geom_id)
    return terrain_ids


def _terrain_height_function(model: mujoco.MjModel) -> Callable[[np.ndarray], float]:
    static = np.flatnonzero(model.geom_bodyid == 0)
    boxes = static[model.geom_type[static] == mujoco.mjtGeom.mjGEOM_BOX]
    planes = static[model.geom_type[static] == mujoco.mjtGeom.mjGEOM_PLANE]
    if not len(planes):
        raise ValueError("contact-terrain walking requires a ground plane")
    if len(boxes) + len(planes) != len(static):
        raise ValueError("contact-terrain walking supports only plane and box terrain")
    if np.any(np.abs(model.geom_quat[static, 1:]) > 1e-12):
        raise ValueError("contact-terrain walking requires axis-aligned terrain")
    positions = model.geom_pos[boxes].copy()
    sizes = model.geom_size[boxes].copy()
    plane_height = float(np.max(model.geom_pos[planes, 2])) if len(planes) else -np.inf

    def height(point: np.ndarray) -> float:
        inside = np.all(np.abs(positions[:, :2] - point[:2]) <= sizes[:, :2], axis=1)
        return float(max(plane_height, np.max(positions[inside, 2] + sizes[inside, 2], initial=-np.inf)))

    return height


def _terrain_contact(data: mujoco.MjData, terrain_ids: set[int]) -> bool:
    return any(
        data.contact[index].geom1 in terrain_ids
        or data.contact[index].geom2 in terrain_ids
        for index in range(data.ncon)
    )


def posture_metrics(
    base_height: np.ndarray, roll: np.ndarray, pitch: np.ndarray
) -> dict[str, float | bool]:
    upright = (
        (base_height >= 0.10)
        & (np.abs(roll) <= np.pi / 3.0)
        & (np.abs(pitch) <= np.pi / 3.0)
    )
    failure_fraction = float(np.count_nonzero(~upright) / upright.size)
    return {
        "upright_fraction": float(upright.mean()),
        "posture_failure_fraction": failure_fraction,
        "fell": bool(np.min(base_height) < 0.10 or failure_fraction > 0.05),
    }


def _terrain_ahead(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    root_qpos_address: int,
    terrain: str,
    characteristic_length_m: float,
) -> float:
    x = float(data.qpos[root_qpos_address]) + characteristic_length_m
    if terrain == "flat":
        height = 0.0
    elif terrain == "ramp":
        height = float(np.clip(np.floor(x / 0.15) * 0.0165, 0.0, 0.264))
    elif terrain == "steps":
        height = 0.0
        for step in range(5):
            step_start = 0.26 + 0.32 * step
            step_end = step_start + 0.32
            if step_start <= x < step_end:
                height = 0.03 * (step + 1)
                break
    else:
        height = 0.0
        for geom_id in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
            if name.startswith(("rough", "stepgrid_")):
                geom_x, geom_y, geom_z = model.geom_pos[geom_id]
                size_x, size_y, size_z = model.geom_size[geom_id, :3]
                if abs(float(geom_x) - x) <= float(size_x) + 0.15 and abs(float(geom_y)) <= float(size_y) + 0.3:
                    height = max(height, float(geom_z + size_z))
    return float(np.clip(height / characteristic_length_m, -1.0, 1.0))


def _observation(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    morphology: MorphologyAdapter,
    qpos_addresses: np.ndarray,
    dof_addresses: np.ndarray,
    root_qpos_address: int,
    root_dof_address: int,
    foot_geom_ids: tuple[set[int], ...],
    terrain: str,
    characteristic_length_m: float,
    sensory_protocol: str = LEGACY_SENSORY_PROTOCOL,
    ground_geom_ids: set[int] | None = None,
    terrain_height_at: Callable[[np.ndarray], float] | None = None,
) -> Observation:
    quaternion = data.qpos[root_qpos_address + 3:root_qpos_address + 7]
    rotation = np.empty(9, dtype=float)
    mujoco.mju_quat2Mat(rotation, quaternion)
    rotation = rotation.reshape(3, 3)
    if sensory_protocol == CONTACT_TERRAIN_PROTOCOL:
        if ground_geom_ids is None or terrain_height_at is None:
            raise ValueError("contact-terrain feedback requires ground geometry and terrain heights")
        contact = np.zeros(6, dtype=bool)
        physical_contact = _foot_ground_contacts(data, foot_geom_ids, ground_geom_ids)
        for leg, controller_leg in enumerate(morphology.controller_leg_indices):
            contact[controller_leg] = physical_contact[leg]
        return Observation(
            joint_position=np.zeros((6, 3)),
            joint_velocity=np.zeros((6, 3)),
            roll_pitch=np.zeros(2),
            body_velocity=np.zeros(3),
            angular_velocity=np.zeros(3),
            foot_contact=contact,
            foot_contact_force=np.zeros(6),
            terrain_ahead=0.0,
            characteristic_length_m=characteristic_length_m,
            body_mass_kg=float(np.sum(model.body_mass)),
            leg_count=morphology.leg_count,
            root_position=data.qpos[root_qpos_address:root_qpos_address + 3].copy(),
            root_rotation=rotation.copy(),
            terrain_height_at=terrain_height_at,
        )
    if sensory_protocol == CONTACT_TERRAIN_SENSORY_PROTOCOL and (
        ground_geom_ids is None or terrain_height_at is None
    ):
        raise ValueError(
            "contact-terrain sensory feedback requires ground geometry and terrain heights"
        )
    roll = float(np.arctan2(rotation[2, 1], rotation[2, 2]))
    pitch = float(np.arctan2(-rotation[2, 0], np.hypot(rotation[2, 1], rotation[2, 2])))
    body_velocity = data.qvel[root_dof_address:root_dof_address + 3].copy()
    foot_contact, foot_contact_force = _foot_sensors(
        model, data, foot_geom_ids,
        ground_geom_ids
        if sensory_protocol in (
            VISION_CONTACT_PROTOCOL,
            CONTACT_TERRAIN_SENSORY_PROTOCOL,
        ) else None,
    )
    canonical_position = np.zeros((6, 3), dtype=float)
    canonical_velocity = np.zeros((6, 3), dtype=float)
    canonical_contact = np.zeros(6, dtype=bool)
    canonical_contact_force = np.zeros(6, dtype=float)
    canonical_foot_position = np.zeros((6, 3), dtype=float)
    for leg, controller_leg in enumerate(morphology.controller_leg_indices):
        canonical_position[controller_leg] = (
            (data.qpos[qpos_addresses[leg]] - morphology.morphology_reference)
            * morphology.joint_signs[leg]
            + morphology.controller_reference
        )
        canonical_velocity[controller_leg] = (
            data.qvel[dof_addresses[leg]] * morphology.joint_signs[leg]
        )
        canonical_contact[controller_leg] = foot_contact[leg]
        canonical_contact_force[controller_leg] = foot_contact_force[leg]
        canonical_foot_position[controller_leg] = np.mean(
            [data.geom_xpos[geom_id] for geom_id in foot_geom_ids[leg]],
            axis=0,
        )
    return Observation(
        joint_position=canonical_position,
        joint_velocity=canonical_velocity,
        roll_pitch=np.array([roll, pitch]),
        body_velocity=body_velocity,
        angular_velocity=data.qvel[root_dof_address + 3:root_dof_address + 6].copy(),
        foot_contact=canonical_contact,
        foot_contact_force=canonical_contact_force,
        terrain_ahead=(
            _visual_terrain_proximity(model, data, root_qpos_address, characteristic_length_m)
            if sensory_protocol == VISION_CONTACT_PROTOCOL
            else _terrain_ahead(model, data, root_qpos_address, terrain, characteristic_length_m)
        ),
        characteristic_length_m=characteristic_length_m,
        body_mass_kg=float(np.sum(model.body_mass)),
        leg_count=morphology.leg_count,
        root_position=data.qpos[root_qpos_address:root_qpos_address + 3].copy(),
        root_rotation=rotation.copy(),
        foot_position=canonical_foot_position,
        terrain_height_at=terrain_height_at,
    )


def run_episode(
    model: mujoco.MjModel,
    controller: Any,
    *,
    duration: float = 6.0,
    controller_dt: float = 0.002,
    terrain: str = "flat",
    output: str | Path | None = None,
    render: bool = False,
    characteristic_length_m: float | None = None,
    morphology: MorphologyAdapter | None = None,
    measure_supported_gait: bool = False,
) -> dict[str, Any]:
    morphology = hexapod_adapter() if morphology is None else morphology
    required_model = getattr(controller, "required_morphology_model", None)
    if required_model is not None and morphology.model_version != required_model:
        raise ValueError(f"controller requires morphology model {required_model}")
    expected_joint_shape = (morphology.leg_count, 3)
    if (
        len(morphology.actuator_names) != morphology.leg_count
        or len(morphology.foot_geom_names) != morphology.leg_count
        or len(morphology.controller_leg_indices) != morphology.leg_count
        or morphology.joint_limits.shape != (*expected_joint_shape, 2)
        or morphology.joint_signs.shape != expected_joint_shape
        or morphology.initial_joint_position.shape != expected_joint_shape
        or morphology.controller_reference.shape != (3,)
        or morphology.morphology_reference.shape != (3,)
        or len(set(morphology.controller_leg_indices)) != morphology.leg_count
        or any(index < 0 or index >= 6 for index in morphology.controller_leg_indices)
    ):
        raise ValueError(f"invalid joint or controller mapping for {morphology.name}")
    characteristic_length_m = (
        morphology.characteristic_length_m
        if characteristic_length_m is None
        else characteristic_length_m
    )
    if duration <= 0 or controller_dt <= 0 or characteristic_length_m <= 0:
        raise ValueError("duration, controller_dt, and characteristic_length_m must be positive")
    physics_steps = round(controller_dt / model.opt.timestep)
    if physics_steps < 1 or not np.isclose(
        physics_steps * model.opt.timestep, controller_dt, rtol=0, atol=1e-10
    ):
        raise ValueError("controller_dt must be an integer multiple of physics timestep")
    total_steps = round(duration / controller_dt)
    if total_steps < 1:
        raise ValueError("duration must cover at least one controller update")

    data = mujoco.MjData(model)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    else:
        mujoco.mj_resetData(model, data)
    root_joint_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, morphology.root_joint_name
    )
    if root_joint_id < 0:
        raise ValueError(f"model is missing root joint {morphology.root_joint_name}")
    if model.jnt_type[root_joint_id] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"morphology {morphology.name} must use a floating root joint")
    root_qpos_address = int(model.jnt_qposadr[root_joint_id])
    root_dof_address = int(model.jnt_dofadr[root_joint_id])
    data.qpos[root_qpos_address:root_qpos_address + 3] = morphology.initial_root_position
    data.qpos[root_qpos_address + 3:root_qpos_address + 7] = (1.0, 0.0, 0.0, 0.0)
    qpos_addresses, dof_addresses = _joint_addresses(model, morphology)
    data.qpos[qpos_addresses] = morphology.initial_joint_position
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    actuator_ids = np.array(
        [
            [
                mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_name
                )
                for actuator_name in names
            ]
            for names in morphology.actuator_names
        ],
        dtype=int,
    )
    if np.any(actuator_ids < 0):
        raise ValueError("model is missing one or more required position actuators")
    ctrl_limits = model.actuator_ctrlrange[actuator_ids]
    ankle_actuator_ids = np.empty((0, 2), dtype=int)
    ankle_qpos_addresses = np.empty((0, 2), dtype=int)
    ankle_ctrl_limits = np.empty((0, 2, 2), dtype=float)
    if morphology.ankle_actuator_names:
        if (
            morphology.name != "biped"
            or len(morphology.ankle_actuator_names) != morphology.leg_count
            or any(len(names) != 2 for names in morphology.ankle_actuator_names)
        ):
            raise ValueError("ankle actuators must provide roll and pitch for every biped leg")
        ankle_actuator_ids = np.array(
            [
                [
                    mujoco.mj_name2id(
                        model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_name
                    )
                    for actuator_name in names
                ]
                for names in morphology.ankle_actuator_names
            ],
            dtype=int,
        )
        if np.any(ankle_actuator_ids < 0):
            raise ValueError("model is missing one or more required ankle actuators")
        ankle_joint_ids = model.actuator_trnid[ankle_actuator_ids, 0]
        if np.any(ankle_joint_ids < 0):
            raise ValueError("ankle actuators must target hinge joints")
        ankle_qpos_addresses = model.jnt_qposadr[ankle_joint_ids]
        ankle_ctrl_limits = model.actuator_ctrlrange[ankle_actuator_ids]

    controller.reset()
    sensory_protocol = getattr(controller, "sensory_protocol", LEGACY_SENSORY_PROTOCOL)
    if sensory_protocol not in SENSORY_PROTOCOLS:
        raise ValueError(f"unsupported sensory protocol: {sensory_protocol}")
    balance_protocol = getattr(controller, "balance_protocol", NO_BALANCE_PROTOCOL)
    if balance_protocol not in BALANCE_PROTOCOLS:
        raise ValueError(f"unsupported balance protocol: {balance_protocol}")
    if balance_protocol != NO_BALANCE_PROTOCOL and morphology.name != "biped":
        raise ValueError("biped support gate requires a biped")
    initial_position = data.qpos[root_qpos_address:root_qpos_address + 3].copy()
    positions = []
    neural_outputs = []
    targets = []
    ankle_targets = []
    ankle_positions = []
    contacts = []
    contact_forces = []
    saturation = []
    force_saturation = []
    states = []
    sensory_observations = []
    terrain_contacts = []
    ground_contacts = []
    raised_foot_contacts = []
    nonfoot_ground_contacts = []
    sampled_foot_clearances = []
    sampled_ground_contacts = []
    sampled_nonfoot_contacts = []
    walking_foot_positions = []
    walking_slip_speeds = []
    walking_loaded_contacts = []
    blocked_lifts = []
    balance_scratch = mujoco.MjData(model) if balance_protocol != NO_BALANCE_PROTOCOL else None
    terrain_ids = _terrain_geom_ids(model)
    ground_ids = set(np.flatnonzero(model.geom_bodyid == 0).tolist())
    terrain_height_at = (
        _terrain_height_function(model)
        if sensory_protocol in (
            CONTACT_TERRAIN_PROTOCOL,
            CONTACT_TERRAIN_SENSORY_PROTOCOL,
        ) else None
    )
    foot_geom_ids = []
    for names in morphology.foot_geom_names:
        ids: set[int] = set()
        for name in names:
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if geom_id >= 0:
                ids.add(geom_id)
                continue
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body_id < 0:
                raise ValueError(f"model is missing foot geom/body {name}")
            ids.update(
                geom_id
                for geom_id in range(model.ngeom)
                if model.geom_bodyid[geom_id] == body_id
            )
        if not ids:
            raise ValueError(f"morphology foot {names} has no collision geoms")
        foot_geom_ids.append(ids)
    foot_geom_ids_tuple = tuple(foot_geom_ids)
    all_foot_ids = set().union(*foot_geom_ids_tuple)
    original_geom_groups = model.geom_group.copy()
    if sensory_protocol == VISION_CONTACT_PROTOCOL:
        if np.any((model.geom_bodyid != 0) & (model.geom_group == 2)):
            raise ValueError("visual ray group 2 is already used by moving geometry")
        model.geom_group[model.geom_bodyid == 0] = 2
    force_ranges = model.actuator_forcerange
    viewer = None
    if render:
        from mujoco import viewer as mujoco_viewer

        viewer = mujoco_viewer.launch_passive(model, data)
        viewer.sync()
        time.sleep(0.1)
    render_start = time.perf_counter()

    try:
        for step in range(total_steps):
            if balance_protocol == BIPED_BALANCE_PROTOCOL:
                mujoco.mj_forward(model, data)
            observation = _observation(
                model, data, morphology, qpos_addresses, dof_addresses,
                root_qpos_address, root_dof_address, foot_geom_ids_tuple,
                terrain, characteristic_length_m, sensory_protocol, ground_ids, terrain_height_at,
            )
            sensory_observations.append(observation.vector())
            controller_output = np.asarray(
                controller.step(observation, controller_dt), dtype=float
            )
            target = controller_output.copy()
            if target.shape != (6, 3) or not np.all(np.isfinite(target)):
                raise ValueError("controller must return finite (6, 3) canonical joint targets")
            if (
                sensory_protocol == VISION_CONTACT_PROTOCOL
                and not getattr(controller, "uses_internal_sensory_feedback", False)
            ):
                _apply_shared_sensory_feedback(target, observation, morphology)
            if getattr(controller, "apply_postural_reflex", True):
                _apply_postural_reflex(target, observation, morphology)
            physical_target = np.empty((morphology.leg_count, 3), dtype=float)
            for leg, controller_leg in enumerate(morphology.controller_leg_indices):
                physical_target[leg] = (
                    (target[controller_leg] - morphology.controller_reference)
                    * morphology.joint_signs[leg]
                    + morphology.morphology_reference
                )
            physical_target = np.clip(
                physical_target,
                morphology.joint_limits[:, :, 0],
                morphology.joint_limits[:, :, 1],
            )
            if balance_protocol != NO_BALANCE_PROTOCOL:
                assert balance_scratch is not None
                blocked_lifts.append(_biped_support_gate(
                    model, data, morphology, physical_target, qpos_addresses,
                    foot_geom_ids_tuple, ground_ids, int(model.jnt_bodyid[root_joint_id]),
                    balance_scratch,
                ))
                physical_target = np.clip(
                    physical_target, morphology.joint_limits[:, :, 0],
                    morphology.joint_limits[:, :, 1],
                )
            data.ctrl[actuator_ids] = physical_target
            applied_targets = data.ctrl[actuator_ids]
            target_saturation = (
                np.isclose(applied_targets, ctrl_limits[:, :, 0], atol=1e-8)
                | np.isclose(applied_targets, ctrl_limits[:, :, 1], atol=1e-8)
            )
            if ankle_actuator_ids.size:
                ankle_target = np.clip(
                    _ankle_balance_targets(
                        observation,
                        morphology,
                        roll_reference_rad=float(
                            getattr(controller, "ankle_roll_reference_rad", 0.0)
                        ),
                    ),
                    ankle_ctrl_limits[:, :, 0],
                    ankle_ctrl_limits[:, :, 1],
                )
                data.ctrl[ankle_actuator_ids] = ankle_target
                ankle_targets.append(ankle_target.copy())
                target_saturation = np.concatenate(
                    (
                        target_saturation.reshape(-1),
                        (
                            np.isclose(
                                ankle_target, ankle_ctrl_limits[:, :, 0], atol=1e-8
                            )
                            | np.isclose(
                                ankle_target, ankle_ctrl_limits[:, :, 1], atol=1e-8
                            )
                        ).reshape(-1),
                    )
                )
            saturation.append(target_saturation)
            for _ in range(physics_steps):
                mujoco.mj_step(model, data)
            if ankle_actuator_ids.size:
                ankle_positions.append(data.qpos[ankle_qpos_addresses].copy())
            positions.append(
                data.qpos[root_qpos_address:root_qpos_address + 3].copy()
            )
            neural_outputs.append(controller_output.copy())
            targets.append(physical_target.copy())
            foot_contact, foot_force = _foot_sensors(
                model, data, foot_geom_ids_tuple
            )
            contacts.append(foot_contact)
            contact_forces.append(foot_force)
            terrain_contacts.append(_terrain_contact(data, terrain_ids))
            ground_contacts.append(
                _foot_ground_contacts(data, foot_geom_ids_tuple, ground_ids)
            )
            if sensory_protocol in (
                CONTACT_TERRAIN_PROTOCOL,
                CONTACT_TERRAIN_SENSORY_PROTOCOL,
            ):
                walking_foot_positions.append(np.array([
                    np.mean(data.geom_xpos[list(ids)], axis=0) for ids in foot_geom_ids_tuple
                ]))
                slip_speeds, loaded = _foot_ground_slip(
                    model, data, foot_geom_ids_tuple, ground_ids
                )
                walking_slip_speeds.append(slip_speeds)
                walking_loaded_contacts.append(loaded)
            raised_foot_contacts.append(
                _foot_ground_contacts(data, foot_geom_ids_tuple, terrain_ids)
            )
            nonfoot_ground_contacts.append(any(
                (contact.geom1 in ground_ids and contact.geom2 not in all_foot_ids)
                or (contact.geom2 in ground_ids and contact.geom1 not in all_foot_ids)
                for contact in data.contact[:data.ncon]
            ))
            if (
                sensory_protocol in (
                    VISION_CONTACT_PROTOCOL,
                    CONTACT_TERRAIN_PROTOCOL,
                    CONTACT_TERRAIN_SENSORY_PROTOCOL,
                )
                and step % max(1, round(0.05 / controller_dt)) == 0
            ):
                if sensory_protocol in (
                    CONTACT_TERRAIN_PROTOCOL,
                    CONTACT_TERRAIN_SENSORY_PROTOCOL,
                ):
                    assert terrain_height_at is not None
                    clearances = []
                    for ids in foot_geom_ids_tuple:
                        foot_id = next(iter(ids))
                        if len(ids) != 1 or model.geom_type[foot_id] != mujoco.mjtGeom.mjGEOM_SPHERE:
                            raise ValueError("contact-terrain clearance requires spherical feet")
                        foot = data.geom_xpos[foot_id]
                        clearances.append(max(0.0, foot[2] - model.geom_size[foot_id, 0] - terrain_height_at(foot[:2])))
                    sampled_foot_clearances.append(np.asarray(clearances))
                else:
                    sampled_foot_clearances.append(
                        _foot_ground_clearances(model, data, foot_geom_ids_tuple, characteristic_length_m)
                    )
                sampled_ground_contacts.append(ground_contacts[-1])
                sampled_nonfoot_contacts.append(nonfoot_ground_contacts[-1])
            force_saturation.append(
                np.isclose(
                    np.abs(data.actuator_force), force_ranges[:, 1], atol=1e-6
                )
            )
            states.append(
                {
                    "time": float(data.time),
                    "qpos": data.qpos.copy(),
                    "joint_position": data.qpos[qpos_addresses].copy(),
                    "joint_velocity": data.qvel[dof_addresses].copy(),
                    "base_quaternion": data.qpos[
                        root_qpos_address + 3:root_qpos_address + 7
                    ].copy(),
                    "base_velocity": data.qvel[
                        root_dof_address:root_dof_address + 6
                    ].copy(),
                    "actuator_force": data.actuator_force.copy(),
                    "generalized_actuator_force": data.qfrc_actuator.copy(),
                    "neural_state": np.asarray(
                        getattr(controller, "state", getattr(controller, "oscillator", [])),
                        dtype=float,
                    ).copy(),
                }
            )
            if viewer is not None and viewer.is_running():
                viewer.sync()
                remaining = len(positions) * controller_dt - (
                    time.perf_counter() - render_start
                )
                if remaining > 0:
                    time.sleep(remaining)
    finally:
        if viewer is not None:
            viewer.close()
        model.geom_group[:] = original_geom_groups

    positions_array = np.asarray(positions)
    contacts_array = np.asarray(contacts, dtype=bool)
    ground_contacts_array = np.asarray(ground_contacts, dtype=bool)
    raised_foot_contacts_array = np.asarray(raised_foot_contacts, dtype=bool)
    saturation_array = np.asarray(saturation, dtype=bool)
    force_saturation_array = np.asarray(force_saturation, dtype=bool)
    times = (np.arange(total_steps) + 1) * controller_dt
    displacement = positions_array[-1, :2] - initial_position[:2]
    base_height = positions_array[:, 2]
    forward_velocity = np.diff(
        positions_array[:, 0], prepend=initial_position[0]
    ) / controller_dt
    speed_window_steps = max(
        1, round(SPEED_WINDOW_DURATION_S / controller_dt)
    )
    window_forward_speed_m_s = [
        float(np.mean(forward_velocity[start:start + speed_window_steps]))
        for start in range(0, len(forward_velocity), speed_window_steps)
    ]
    body_mass = float(np.sum(model.body_mass))
    characteristic_length = characteristic_length_m
    velocity_scale = np.sqrt(GRAVITY_M_S2 * characteristic_length)
    force_scale = body_mass * GRAVITY_M_S2
    torque_scale = force_scale * characteristic_length
    actuator_force_array = np.asarray([s["actuator_force"] for s in states])
    foot_force_array = np.asarray(contact_forces)
    roll_pitch_yaw = np.array(
        [
            [
                np.arctan2(
                    np.asarray(s["base_quaternion"])[2] * np.asarray(s["base_quaternion"])[3]
                    + np.asarray(s["base_quaternion"])[0] * np.asarray(s["base_quaternion"])[1],
                    0.5 - np.asarray(s["base_quaternion"])[1] ** 2
                    - np.asarray(s["base_quaternion"])[2] ** 2,
                ),
                np.arcsin(
                    np.clip(
                        2
                        * (
                            np.asarray(s["base_quaternion"])[0]
                            * np.asarray(s["base_quaternion"])[2]
                            - np.asarray(s["base_quaternion"])[3]
                            * np.asarray(s["base_quaternion"])[1]
                        ),
                        -1,
                        1,
                    )
                ),
                np.arctan2(
                    2.0
                    * (
                        np.asarray(s["base_quaternion"])[0]
                        * np.asarray(s["base_quaternion"])[3]
                        + np.asarray(s["base_quaternion"])[1]
                        * np.asarray(s["base_quaternion"])[2]
                    ),
                    1.0
                    - 2.0
                    * (
                        np.asarray(s["base_quaternion"])[2] ** 2
                        + np.asarray(s["base_quaternion"])[3] ** 2
                    ),
                ),
            ]
            for s in states
        ]
    )
    yaw_error = np.arctan2(
        np.sin(roll_pitch_yaw[:, 2] - roll_pitch_yaw[0, 2]),
        np.cos(roll_pitch_yaw[:, 2] - roll_pitch_yaw[0, 2]),
    )
    posture = posture_metrics(
        base_height, roll_pitch_yaw[:, 0], roll_pitch_yaw[:, 1]
    )
    gait_groups = getattr(controller, "gait_groups", None)
    gait = gait_metrics(
        ground_contacts_array, morphology.name, controller_dt,
        gait_groups=gait_groups,
    )
    mean_speed_leg_lengths_s = float(
        displacement[0] / times[-1] / characteristic_length
    )
    raised_terrain_required = terrain in {
        "randomized", "randomized_steps", "rough", "steps", "ramp"
    }
    raised_contact = bool(np.any(raised_foot_contacts_array))
    nonfoot_contact_fraction = float(np.mean(nonfoot_ground_contacts))
    if sampled_foot_clearances:
        clearances = np.asarray(sampled_foot_clearances)
        max_swing_clearance = _maximum_unsupported_foot_clearance(
            clearances, np.asarray(sampled_ground_contacts, dtype=bool),
            np.asarray(sampled_nonfoot_contacts, dtype=bool),
        )
        clearance_satisfied = bool(np.all(max_swing_clearance >= 0.02 * characteristic_length))
    else:
        max_swing_clearance = None
        clearance_satisfied = None
    lateral_deviation_rms_per_leg_length = float(
        np.sqrt(
            np.mean((positions_array[:, 1] - initial_position[1]) ** 2)
        )
        / characteristic_length
    )
    metrics: dict[str, Any] = {
        "duration_s": float(times[-1]),
        "distance_x_m": float(displacement[0]),
        "distance_y_m": float(displacement[1]),
        "lateral_displacement_per_leg_length": float(
            abs(displacement[1]) / characteristic_length
        ),
        "lateral_deviation_rms_per_leg_length": lateral_deviation_rms_per_leg_length,
        "straightness_limit_per_leg_length": STRAIGHTNESS_LIMIT_PER_LEG_LENGTH,
        "straightness_constraint_satisfied": (
            lateral_deviation_rms_per_leg_length
            <= STRAIGHTNESS_LIMIT_PER_LEG_LENGTH
        ),
        "displacement_xy_m": float(np.linalg.norm(displacement)),
        "mean_forward_speed_m_s": float(displacement[0] / times[-1]),
        "mean_forward_speed_leg_lengths_s": mean_speed_leg_lengths_s,
        "minimum_forward_speed_leg_lengths_s": 0.4,
        "progress_constraint_satisfied": bool(mean_speed_leg_lengths_s >= 0.4),
        "window_forward_speed_m_s": window_forward_speed_m_s,
        "speed_window_duration_s": float(SPEED_WINDOW_DURATION_S),
        "dimensionless_distance_per_leg_length": float(
            np.linalg.norm(displacement) / characteristic_length
        ),
        "dimensionless_mean_forward_speed": float(
            displacement[0] / times[-1] / velocity_scale
        ),
        "froude_number_forward": float(
            (displacement[0] / times[-1]) ** 2
            / (GRAVITY_M_S2 * characteristic_length)
        ),
        "dimensionless_duration": float(
            times[-1] * np.sqrt(GRAVITY_M_S2 / characteristic_length)
        ),
        "mean_absolute_forward_speed_m_s": float(np.mean(np.abs(forward_velocity))),
        "minimum_base_height_m": float(np.min(base_height)),
        "normalized_minimum_height_deficit": float(
            max(0.0, 0.10 - float(np.min(base_height)))
            / characteristic_length
        ),
        "maximum_abs_roll_rad": float(np.max(np.abs(roll_pitch_yaw[:, 0]))),
        "maximum_abs_pitch_rad": float(np.max(np.abs(roll_pitch_yaw[:, 1]))),
        "heading_error_rms_rad": float(np.sqrt(np.mean(yaw_error**2))),
        "maximum_abs_heading_error_rad": float(np.max(np.abs(yaw_error))),
        **posture,
        "contact_fraction_per_foot": contacts_array.mean(axis=0).tolist(),
        "mean_number_of_contacts": float(contacts_array.sum(axis=1).mean()),
        "terrain_interaction_fraction": float(np.mean(terrain_contacts)),
        "ground_contact_fraction_per_foot": ground_contacts_array.mean(axis=0).tolist(),
        "raised_terrain_foot_contact_fraction": float(
            np.mean(np.any(raised_foot_contacts_array, axis=1))
        ),
        "raised_terrain_foot_contact_per_foot": raised_foot_contacts_array.mean(axis=0).tolist(),
        "raised_terrain_foot_contact_satisfied": (
            raised_contact if raised_terrain_required else True
        ),
        "nonfoot_ground_contact_fraction": nonfoot_contact_fraction,
        "nonfoot_support_failure": bool(nonfoot_contact_fraction > 0.01),
        "maximum_swing_foot_clearance_m": (
            max_swing_clearance.tolist() if max_swing_clearance is not None else None
        ),
        "minimum_swing_foot_clearance_m": 0.02 * characteristic_length,
        "foot_clearance_constraint_satisfied": clearance_satisfied,
        **gait,
        "locomotion_constraints_satisfied": bool(
            mean_speed_leg_lengths_s >= 0.4
            and gait["gait_constraint_satisfied"]
            and (raised_contact if raised_terrain_required else True)
            and not posture["fell"]
            and nonfoot_contact_fraction <= 0.01
            and clearance_satisfied is not False
        ),
        "sensory_protocol": sensory_protocol,
        "actuator_command_saturation_fraction": float(saturation_array.mean()),
        "actuator_force_saturation_fraction": float(force_saturation_array.mean()),
        "dimensionless_actuator_torque_rms": float(
            np.sqrt(np.mean(actuator_force_array**2)) / torque_scale
        ),
        "mean_normal_foot_force_fraction_body_weight": float(
            np.mean(np.sum(foot_force_array, axis=1)) / force_scale
        ),
        "roll_rms_rad": float(np.sqrt(np.mean(roll_pitch_yaw[:, 0] ** 2))),
        "pitch_rms_rad": float(np.sqrt(np.mean(roll_pitch_yaw[:, 1] ** 2))),
        "terrain": terrain,
        "physics_timestep_s": float(model.opt.timestep),
        "controller_timestep_s": float(controller_dt),
        "characteristic_leg_length_m": characteristic_length,
        "body_mass_kg": body_mass,
        "morphology": morphology.name,
    }
    walking_trace = {}
    if walking_foot_positions:
        foot_positions = np.asarray(walking_foot_positions)
        slip_speeds = np.asarray(walking_slip_speeds)
        loaded_contacts = np.asarray(walking_loaded_contacts)
        walking = _walking_step_metrics(
            foot_positions, ground_contacts_array, np.asarray(sampled_foot_clearances),
            controller_dt, 0.02 * characteristic_length,
        )
        slip_distance = slip_speeds.sum(axis=0) * controller_dt
        steps = np.asarray(walking["forward_swing_count_per_foot"]) + np.asarray(
            walking["nonforward_swing_count_per_foot"]
        )
        metrics.update(walking)
        metrics["grounded_slip_distance_m_per_foot"] = slip_distance.tolist()
        metrics["grounded_contact_duration_s_per_foot"] = (
            loaded_contacts.sum(axis=0) * controller_dt
        ).tolist()
        metrics["grounded_slip_distance_per_swing_m_per_foot"] = [
            float(distance / count) if count else None
            for distance, count in zip(slip_distance, steps)
        ]
        walking_trace = {
            "foot_position_world": foot_positions,
            "grounded_slip_speed_m_s": slip_speeds,
            "grounded_loaded_contact": loaded_contacts,
        }
    if balance_protocol != NO_BALANCE_PROTOCOL:
        metrics["balance_protocol"] = balance_protocol
        metrics["balance_blocked_lift_fraction_per_foot"] = (
            np.asarray(blocked_lifts, dtype=bool).mean(axis=0).tolist()
        )
    if ankle_actuator_ids.size:
        metrics["ankle_balance_protocol"] = BIPED_ANKLE_BALANCE_PROTOCOL
        metrics["ankle_balance_reflex_gains"] = {
            "roll": [
                BIPED_ANKLE_ROLL_REFLEX_KP,
                BIPED_ANKLE_ROLL_REFLEX_KD,
            ],
            "pitch": [
                BIPED_ANKLE_PITCH_REFLEX_KP,
                BIPED_ANKLE_PITCH_REFLEX_KD,
            ],
        }
    if measure_supported_gait:
        supported = (
            ~np.asarray(nonfoot_ground_contacts, dtype=bool)
            & (base_height >= 0.10)
            & (np.abs(roll_pitch_yaw[:, 0]) <= np.pi / 3.0)
            & (np.abs(roll_pitch_yaw[:, 1]) <= np.pi / 3.0)
        )
        supported_gait = gait_metrics(
            ground_contacts_array, morphology.name, controller_dt, supported,
            gait_groups=gait_groups,
        )
        supported_velocity = np.where(supported, forward_velocity, 0.0)
        supported_speed = float(np.mean(supported_velocity) / characteristic_length)
        supported_raised_contact = bool(
            np.any(raised_foot_contacts_array & supported[:, None])
        )
        if sampled_foot_clearances:
            sample_stride = max(1, round(0.05 / controller_dt))
            supported_clearance = _maximum_unsupported_foot_clearance(
                np.asarray(sampled_foot_clearances),
                np.asarray(sampled_ground_contacts, dtype=bool),
                ~supported[::sample_stride],
            )
            supported_clearance_satisfied = bool(
                np.all(supported_clearance >= 0.02 * characteristic_length)
            )
        else:
            supported_clearance = None
            supported_clearance_satisfied = None
        metrics.update({
            "supported_fraction": float(np.mean(supported)),
            "supported_mean_forward_speed_leg_lengths_s": supported_speed,
            "supported_window_forward_speed_m_s": [
                float(np.mean(supported_velocity[start:start + speed_window_steps]))
                for start in range(0, len(supported_velocity), speed_window_steps)
            ],
            "supported_gait_coordination_fraction": supported_gait["gait_coordination_fraction"],
            "supported_ground_touchdowns_per_foot": supported_gait["ground_touchdowns_per_foot"],
            "supported_ground_liftoffs_per_foot": supported_gait["ground_liftoffs_per_foot"],
            "supported_gait_constraint_satisfied": supported_gait["gait_constraint_satisfied"],
            "supported_progress_constraint_satisfied": supported_speed >= 0.4,
            "supported_raised_terrain_foot_contact_satisfied": (
                supported_raised_contact if raised_terrain_required else True
            ),
            "supported_maximum_swing_foot_clearance_m": (
                supported_clearance.tolist() if supported_clearance is not None else None
            ),
            "supported_foot_clearance_constraint_satisfied": supported_clearance_satisfied,
        })
        metrics["locomotion_constraints_satisfied"] &= (
            supported_speed >= 0.4
            and supported_gait["gait_constraint_satisfied"]
            and (supported_raised_contact if raised_terrain_required else True)
            and supported_clearance_satisfied is not False
        )

    if output is not None:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_path.with_suffix(".npz"),
            time=times,
            base_position=positions_array,
            qpos=np.asarray([s["qpos"] for s in states]),
            neural_output=np.asarray(neural_outputs),
            joint_position_target=np.asarray(targets),
            joint_position=np.asarray([s["joint_position"] for s in states]),
            joint_velocity=np.asarray([s["joint_velocity"] for s in states]),
            foot_contact=contacts_array,
            foot_contact_force=np.asarray(contact_forces),
            terrain_contact=np.asarray(terrain_contacts, dtype=bool),
            foot_ground_contact=ground_contacts_array,
            foot_raised_terrain_contact=raised_foot_contacts_array,
            sensory_observation=np.asarray(sensory_observations),
            base_velocity=np.asarray([s["base_velocity"] for s in states]),
            actuator_force=np.asarray([s["actuator_force"] for s in states]),
            generalized_actuator_force=np.asarray(
                [s["generalized_actuator_force"] for s in states]
            ),
            neural_state=np.asarray([s["neural_state"] for s in states]),
            ankle_position_target=(
                np.asarray(ankle_targets)
                if ankle_targets else np.empty((total_steps, 0), dtype=float)
            ),
            ankle_joint_position=(
                np.asarray(ankle_positions)
                if ankle_positions else np.empty((total_steps, 0), dtype=float)
            ),
            **walking_trace,
        )
        with output_path.with_suffix(".json").open("w", encoding="utf-8") as file:
            json.dump(metrics, file, indent=2)
        with output_path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(
                ["time_s", "x_m", "y_m", "z_m", "forward_speed_m_s", "contacts"]
            )
            for time_s, position, velocity, contact in zip(
                times, positions_array, forward_velocity, contacts_array
            ):
                writer.writerow(
                    [time_s, *position.tolist(), velocity, int(contact.sum())]
                )
    return metrics
