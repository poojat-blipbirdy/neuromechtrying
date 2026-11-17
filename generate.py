from __future__ import annotations

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import mujoco
import numpy as np

from .morphology import (
    MorphologyAdapter,
    biped_adapter,
    hexapod_adapter,
    make_biped_xml,
    make_quadruped_xml,
    quadruped_adapter,
)
from .world import _terrain, make_hexapod_xml


@dataclass(frozen=True)
class MorphologyVariation:
    morphology: str
    seed: int
    size_scale: float
    density_scale: float
    actuator_scale: float
    paired_leg_scales: tuple[float, ...]


_BUILDERS = {
    "hexapod": (make_hexapod_xml, hexapod_adapter, ("coxa0", "coxa1", "coxa2", "coxa3", "coxa4", "coxa5"), (0, 1, 2, 0, 1, 2)),
    "quadruped": (make_quadruped_xml, quadruped_adapter, ("front_left_hip", "front_right_hip", "rear_left_hip", "rear_right_hip"), (0, 0, 1, 1)),
    "biped": (make_biped_xml, biped_adapter, ("hipR", "hipL"), (0, 0)),
}
_TERRAINS = ("flat", "ramp", "steps", "rough", "randomized", "randomized_steps")


def make_terrain_xml(
    terrain: str, seed: int, characteristic_length_m: float,
) -> str:
    if seed < 0 or not np.isfinite(characteristic_length_m) or characteristic_length_m <= 0:
        raise ValueError("terrain seed must be nonnegative and characteristic length positive and finite")
    root = ET.Element("mujoco", model="generated_terrain")
    worldbody = ET.SubElement(root, "worldbody")
    _terrain(worldbody, terrain, seed, characteristic_length_m)
    return ET.tostring(root, encoding="unicode")


def sample_morphology(morphology: str, seed: int) -> MorphologyVariation:
    if morphology not in _BUILDERS:
        raise ValueError(f"unsupported morphology: {morphology}")
    if seed < 0:
        raise ValueError("morphology seed must be nonnegative")
    rng = np.random.default_rng(seed)
    pair_count = max(_BUILDERS[morphology][3]) + 1
    return MorphologyVariation(
        morphology=morphology,
        seed=seed,
        size_scale=float(rng.uniform(0.85, 1.15)),
        density_scale=float(rng.uniform(0.8, 1.2)),
        actuator_scale=float(rng.uniform(0.85, 1.15)),
        paired_leg_scales=tuple(float(value) for value in rng.uniform(0.9, 1.1, pair_count)),
    )


def _scale_values(element: ET.Element, attribute: str, factor: float) -> None:
    if attribute in element.attrib:
        values = np.fromstring(element.attrib[attribute], sep=" ")
        element.set(attribute, " ".join(f"{value * factor:.12g}" for value in values))


def _scale_body(body: ET.Element, length: float, density: float, *, preserve_attachment: bool = False) -> None:
    for element in body.iter():
        if not (preserve_attachment and element is body):
            _scale_values(element, "pos", length)
        if element.tag == "geom":
            _scale_values(element, "size", length)
            _scale_values(element, "fromto", length)
        elif element.tag == "inertial":
            _scale_values(element, "mass", density * length**3)
            _scale_values(element, "diaginertia", density * length**5)
            _scale_values(element, "fullinertia", density * length**5)


def generate_morphology(
    variation: MorphologyVariation,
    *,
    terrain: str = "randomized",
    terrain_seed: int = 0,
    timestep: float = 0.001,
) -> tuple[str, MorphologyAdapter]:
    if variation.morphology not in _BUILDERS:
        raise ValueError(f"unsupported morphology: {variation.morphology}")
    builder, adapter_factory, leg_names, pair_indices = _BUILDERS[variation.morphology]
    scales = (
        variation.size_scale,
        variation.density_scale,
        variation.actuator_scale,
        *variation.paired_leg_scales,
    )
    if variation.seed < 0 or terrain_seed < 0 or len(variation.paired_leg_scales) != max(pair_indices) + 1:
        raise ValueError("invalid seeds or number of bilateral leg-pair scales")
    if not all(np.isfinite(value) and value > 0 for value in scales):
        raise ValueError("morphology scales must be positive and finite")

    root = ET.fromstring(builder(terrain="flat", timestep=timestep))
    worldbody = root.find("worldbody")
    assert worldbody is not None
    body = worldbody.find("body")
    assert body is not None
    _scale_body(body, variation.size_scale, variation.density_scale)
    for name, pair in zip(leg_names, pair_indices):
        leg = body.find(f"body[@name='{name}']")
        if leg is None:
            raise ValueError(f"missing leg attachment {name}")
        _scale_body(leg, variation.paired_leg_scales[pair], 1.0, preserve_attachment=True)

    adapter = adapter_factory()
    mean_leg_scale = float(np.mean([variation.paired_leg_scales[pair] for pair in pair_indices]))
    characteristic_length = adapter.characteristic_length_m * variation.size_scale * mean_leg_scale
    force_scale = variation.density_scale * variation.size_scale**4 * variation.actuator_scale
    actuator = root.find("actuator")
    assert actuator is not None
    for servo in actuator:
        for attribute in ("kp", "kv", "forcerange"):
            _scale_values(servo, attribute, force_scale)
    default_joint = root.find("./default/joint")
    assert default_joint is not None
    _scale_values(default_joint, "damping", force_scale)
    _scale_values(default_joint, "armature", variation.density_scale * variation.size_scale**5)

    key = root.find("./keyframe/key")
    assert key is not None
    qpos = np.fromstring(key.attrib["qpos"], sep=" ")
    qpos[:3] *= variation.size_scale
    key.set("qpos", " ".join(f"{value:.12g}" for value in qpos))

    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    foot_heights = []
    for foot_names in adapter.foot_geom_names:
        for name in foot_names:
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if geom_id < 0 or model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_SPHERE:
                raise ValueError(f"expected a spherical foot geom: {name}")
            foot_heights.append(float(data.geom_xpos[geom_id, 2] - model.geom_size[geom_id, 0]))
    qpos[2] -= min(foot_heights)
    key.set("qpos", " ".join(f"{value:.12g}" for value in qpos))

    ground = worldbody.find("geom[@name='ground']")
    assert ground is not None
    worldbody.remove(ground)
    _terrain(worldbody, terrain, terrain_seed, characteristic_length)
    variation_id = hashlib.sha256(
        json.dumps(asdict(variation), sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    adapter = replace(
        adapter,
        model_version=f"{adapter.model_version}-symmetric-v1-{variation_id}",
        characteristic_length_m=characteristic_length,
        initial_root_position=qpos[:3].copy(),
        actuator_kp=adapter.actuator_kp * force_scale,
        actuator_kv=adapter.actuator_kv * force_scale,
        actuator_force_limit=adapter.actuator_force_limit * force_scale,
    )
    return ET.tostring(root, encoding="unicode"), adapter


def make_generated_model(
    morphology: str, morphology_seed: int, *, terrain: str = "randomized",
    terrain_seed: int = 0, timestep: float = 0.001,
) -> tuple[mujoco.MjModel, MorphologyAdapter]:
    xml, adapter = generate_morphology(
        sample_morphology(morphology, morphology_seed),
        terrain=terrain, terrain_seed=terrain_seed, timestep=timestep,
    )
    return mujoco.MjModel.from_xml_string(xml), adapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate symmetric morphologies and seeded terrains.")
    modes = parser.add_subparsers(dest="mode", required=True)
    morphology_parser = modes.add_parser("morphology")
    morphology_parser.add_argument("--morphology", choices=tuple(_BUILDERS), required=True)
    morphology_parser.add_argument("--morphology-seed", type=int, required=True)
    morphology_parser.add_argument("--terrain", choices=_TERRAINS, default="randomized")
    morphology_parser.add_argument("--terrain-seed", type=int, default=0)
    morphology_parser.add_argument("--timestep", type=float, default=0.001)
    morphology_parser.add_argument("--output", type=Path, required=True, help="Output MJCF XML path.")
    terrain_parser = modes.add_parser("terrain")
    terrain_parser.add_argument("--terrain", choices=_TERRAINS, default="randomized")
    terrain_parser.add_argument("--seed", type=int, required=True)
    terrain_parser.add_argument("--characteristic-length-m", type=float, required=True)
    terrain_parser.add_argument("--output", type=Path, required=True, help="Output terrain-only MJCF XML path.")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".xml":
        parser.error("--output must be an .xml path")
    if args.mode == "terrain":
        xml = make_terrain_xml(args.terrain, args.seed, args.characteristic_length_m)
        manifest = {
            "terrain": args.terrain,
            "terrain_seed": args.seed,
            "characteristic_length_m": args.characteristic_length_m,
        }
    else:
        variation = sample_morphology(args.morphology, args.morphology_seed)
        xml, adapter = generate_morphology(
            variation, terrain=args.terrain, terrain_seed=args.terrain_seed, timestep=args.timestep,
        )
        manifest = {
            "variation": asdict(variation),
            "model_version": adapter.model_version,
            "characteristic_length_m": adapter.characteristic_length_m,
            "initial_root_position": adapter.initial_root_position.tolist(),
            "terrain": args.terrain,
            "terrain_seed": args.terrain_seed,
            "timestep_s": args.timestep,
        }
    mujoco.MjModel.from_xml_string(xml)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(xml + "\n", encoding="utf-8")
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {args.output} and {args.output.with_suffix('.json')}")


if __name__ == "__main__":
    main()
