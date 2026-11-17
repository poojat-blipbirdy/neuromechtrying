from __future__ import annotations

import numpy as np

from .controllers import VISION_CONTACT_PROTOCOL, Observation
from .morphology import (
    BIPED_FOOT_GEOM_OFFSET_M,
    BIPED_HIP_OFFSETS_M,
    BIPED_SHIN_LENGTH_M,
    BIPED_THIGH_LENGTH_M,
    MorphologyAdapter,
)


class ModelBasedBipedController:
    """Experimental capture-point stance/swing controller for the ankle biped."""

    sensory_protocol = VISION_CONTACT_PROTOCOL
    balance_protocol = "none"
    uses_internal_sensory_feedback = True

    def __init__(
        self,
        morphology: MorphologyAdapter,
        *,
        desired_speed_m_s: float = 0.2,
        swing_duration_s: float = 0.36,
        stance_duration_s: float = 0.24,
        initial_double_support_s: float = 0.16,
        swing_clearance_m: float = 0.06,
    ) -> None:
        if (
            morphology.name != "biped"
            or not morphology.ankle_actuator_names
            or morphology.leg_count != 2
            or morphology.controller_leg_indices != (0, 1)
        ):
            raise ValueError("model-based walking requires the articulated-ankle biped")
        if (
            desired_speed_m_s <= 0
            or swing_duration_s <= 0
            or stance_duration_s <= 0
            or initial_double_support_s < 0
            or swing_clearance_m <= 0
        ):
            raise ValueError("invalid model-based biped gait parameters")
        self.morphology = morphology
        self.desired_speed_m_s = float(desired_speed_m_s)
        self.swing_duration_s = float(swing_duration_s)
        self.stance_duration_s = float(stance_duration_s)
        self.initial_double_support_s = float(initial_double_support_s)
        self.swing_clearance_m = float(swing_clearance_m)
        self.reset()

    def reset(self) -> None:
        self._phase = "double_support"
        self._phase_elapsed = 0.0
        self._initialized = False
        self._swing_leg = 0
        self._support_leg = 1
        self._airborne_seen = False
        self._swing_start = np.zeros(3, dtype=float)
        self._touchdown = np.zeros(3, dtype=float)
        self._anchors = np.zeros((2, 3), dtype=float)
        self._recovery_elapsed = 0.0
        self.ankle_roll_reference_rad = 0.0
        self._roll_shift_start = 0.0
        self._roll_shift_target = 0.0

    def step(self, observation: Observation, dt: float) -> np.ndarray:
        if dt <= 0 or not np.isfinite(dt):
            raise ValueError("dt must be finite and positive")
        root_position, root_rotation, foot_position = self._kinematics(observation)
        contacts = observation.foot_contact[:2]
        if not self._initialized:
            self._anchors[:] = foot_position[:2]
            self._initialized = True
        self._phase_elapsed += dt

        upright = (
            abs(float(observation.roll_pitch[0])) < 0.55
            and abs(float(observation.roll_pitch[1])) < 0.55
            and float(root_position[2]) > 0.30
        )
        if self._phase != "recovery" and not upright:
            self._phase = "recovery"
            self._phase_elapsed = 0.0
            self._recovery_elapsed = 0.0

        if self._phase == "double_support":
            if (
                self._phase_elapsed >= self.initial_double_support_s
                and np.all(contacts)
                and upright
            ):
                self._start_swing(
                    self._swing_leg, root_position, observation, foot_position
                )
        elif self._phase == "swing":
            self._airborne_seen |= not bool(contacts[self._swing_leg])
            landed = (
                self._airborne_seen
                and bool(contacts[self._swing_leg])
                and self._phase_elapsed >= 0.10
            )
            if landed:
                self._finish_swing(foot_position)
            elif self._phase_elapsed >= self.swing_duration_s + 0.35:
                self._phase = "recovery"
                self._phase_elapsed = 0.0
                self._recovery_elapsed = 0.0
        elif self._phase == "stance":
            if not bool(contacts[self._support_leg]):
                self._phase = "recovery"
                self._phase_elapsed = 0.0
                self._recovery_elapsed = 0.0
            elif (
                self._phase_elapsed >= self.stance_duration_s
                and bool(contacts[self._swing_leg])
                and upright
            ):
                self._start_swing(
                    self._swing_leg, root_position, observation, foot_position
                )
        elif self._phase == "recovery":
            if upright and np.all(contacts):
                self._recovery_elapsed += dt
                self._anchors[:] = foot_position[:2]
                if self._recovery_elapsed >= 0.20:
                    self._phase = "double_support"
                    self._phase_elapsed = 0.0
            else:
                self._recovery_elapsed = 0.0

        self._update_roll_reference()
        targets = np.tile(
            self.morphology.controller_reference, (6, 1)
        ).astype(float)
        for leg in range(2):
            controller_leg = self.morphology.controller_leg_indices[leg]
            if self._phase == "swing" and leg == self._swing_leg:
                swing_target = self._swing_foot_target(self._phase_elapsed)
                targets[controller_leg] = self._joint_target(
                    swing_target, leg, root_position, root_rotation
                )
            else:
                if self._phase in {"double_support", "recovery"} and contacts[leg]:
                    self._anchors[leg] = foot_position[controller_leg]
                targets[controller_leg] = self._joint_target(
                    self._anchors[leg], leg, root_position, root_rotation
                )
        return targets

    def _kinematics(
        self, observation: Observation,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if (
            observation.root_position is None
            or observation.root_rotation is None
            or observation.foot_position is None
            or observation.root_position.shape != (3,)
            or observation.root_rotation.shape != (3, 3)
            or observation.foot_position.shape != (6, 3)
        ):
            raise ValueError("model-based biped control requires root and foot kinematics")
        return (
            observation.root_position,
            observation.root_rotation,
            observation.foot_position,
        )

    def _start_swing(
        self,
        leg: int,
        root_position: np.ndarray,
        observation: Observation,
        foot_position: np.ndarray,
    ) -> None:
        controller_leg = self.morphology.controller_leg_indices[leg]
        support = 1 - leg
        self._swing_leg = leg
        self._support_leg = support
        self._roll_shift_target = self._support_roll_reference(support)
        self._roll_shift_start = self._roll_shift_target
        self.ankle_roll_reference_rad = self._roll_shift_target
        self._swing_start = foot_position[controller_leg].copy()
        speed_error = self.desired_speed_m_s - float(observation.body_velocity[0])
        step_length = float(np.clip(0.12 + 0.25 * speed_error, 0.06, 0.20))
        capture_time = float(np.sqrt(max(root_position[2], 0.10) / 9.81))
        side = 1.0 if leg == 0 else -1.0
        roll_correction = (
            0.06 * np.sin(float(observation.roll_pitch[0]))
            + 0.02 * float(observation.angular_velocity[0])
        )
        support_foot = self.morphology.controller_leg_indices[support]
        self._touchdown = np.array(
            [
                root_position[0] + step_length,
                root_position[1]
                + observation.body_velocity[1] * capture_time
                + side * 0.085
                + roll_correction,
                foot_position[support_foot, 2],
            ],
            dtype=float,
        )
        self._phase = "swing"
        self._phase_elapsed = 0.0
        self._airborne_seen = False

    def _finish_swing(self, foot_position: np.ndarray) -> None:
        landed_leg = self._swing_leg
        controller_leg = self.morphology.controller_leg_indices[landed_leg]
        self._anchors[landed_leg] = foot_position[controller_leg]
        self._support_leg = landed_leg
        self._swing_leg = 1 - landed_leg
        self._roll_shift_start = self.ankle_roll_reference_rad
        self._roll_shift_target = self._support_roll_reference(landed_leg)
        self._phase = "stance"
        self._phase_elapsed = 0.0

    @staticmethod
    def _support_roll_reference(leg: int) -> float:
        side = 1.0 if leg == 0 else -1.0
        return side * 0.14

    def _update_roll_reference(self) -> None:
        if self._phase == "double_support":
            support = 1 - self._swing_leg
            target = self._support_roll_reference(support)
            progress = min(
                self._phase_elapsed / max(self.initial_double_support_s, 1e-6),
                1.0,
            )
            self.ankle_roll_reference_rad = target * progress
        elif self._phase == "stance":
            progress = min(
                self._phase_elapsed / self.stance_duration_s, 1.0
            )
            self.ankle_roll_reference_rad = (
                (1.0 - progress) * self._roll_shift_start
                + progress * self._roll_shift_target
            )
        elif self._phase == "recovery":
            self.ankle_roll_reference_rad = 0.0
        else:
            self.ankle_roll_reference_rad = self._roll_shift_target

    def _swing_foot_target(self, elapsed: float) -> np.ndarray:
        u = float(np.clip(elapsed / self.swing_duration_s, 0.0, 1.0))
        smooth = u * u * (3.0 - 2.0 * u)
        target = (1.0 - smooth) * self._swing_start + smooth * self._touchdown
        target[2] += self.swing_clearance_m * np.sin(np.pi * u)
        return target

    def _joint_target(
        self,
        foot_center_world: np.ndarray,
        leg: int,
        root_position: np.ndarray,
        root_rotation: np.ndarray,
    ) -> np.ndarray:
        morphology = self.morphology
        ankle_world = foot_center_world - root_rotation @ BIPED_FOOT_GEOM_OFFSET_M
        local = (
            root_rotation.T @ (ankle_world - root_position)
            - BIPED_HIP_OFFSETS_M[leg]
        )
        q_haa = float(np.arctan2(local[1], max(1e-6, -local[2])))
        sagittal_drop = float(np.hypot(local[1], local[2]))
        distance = float(np.clip(
            np.hypot(local[0], sagittal_drop),
            0.02,
            BIPED_THIGH_LENGTH_M + BIPED_SHIN_LENGTH_M - 1e-4,
        ))
        cosine_knee = np.clip(
            (
                distance**2
                - BIPED_THIGH_LENGTH_M**2
                - BIPED_SHIN_LENGTH_M**2
            )
            / (2.0 * BIPED_THIGH_LENGTH_M * BIPED_SHIN_LENGTH_M),
            -1.0,
            1.0,
        )
        q_kfe = float(np.arccos(cosine_knee))
        direction = float(np.arctan2(-local[0], sagittal_drop))
        knee_offset = float(np.arctan2(
            BIPED_SHIN_LENGTH_M * np.sin(q_kfe),
            BIPED_THIGH_LENGTH_M + BIPED_SHIN_LENGTH_M * np.cos(q_kfe),
        ))
        q_hfe = direction - knee_offset
        physical = np.clip(
            np.array([q_haa, q_hfe, q_kfe], dtype=float),
            morphology.joint_limits[leg, :, 0],
            morphology.joint_limits[leg, :, 1],
        )
        return (
            (physical - morphology.morphology_reference)
            * morphology.joint_signs[leg]
            + morphology.controller_reference
        )
