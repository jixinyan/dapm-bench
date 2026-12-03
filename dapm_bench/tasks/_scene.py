"""Scene pieces shared by several tasks (SAPIEN side only)."""

from __future__ import annotations

import glob
import json
import os

import numpy as np
import sapien
from robotwin.envs.utils import create_actor

from .base import TABLE_Z, UPRIGHT, quat_mul, quat_z


def objects_dir(name: str) -> str:
    """Where a RoboTwin object model's files are (``$ASSETS_PATH/assets/objects/<name>``, as its tasks look)."""
    return os.path.join(os.environ["ASSETS_PATH"], "assets", "objects", name)


def get_available_model_ids(name: str) -> list[int]:
    """The model ids of an object with a ``model_data<id>.json``, sorted (so seeds are portable)."""
    ids = []
    for path in glob.glob(os.path.join(objects_dir(name), "model_data*.json")):
        stem = os.path.basename(path).replace("model_data", "").replace(".json", "")
        if stem.isdigit():
            ids.append(int(stem))
    return sorted(ids)


def model_size_raw(name: str, mid: int) -> np.ndarray:
    """A model's extents before its model_data scale."""
    with open(os.path.join(objects_dir(name), f"model_data{mid}.json"), encoding="utf-8") as f:
        return np.asarray(json.load(f)["extents"], float)


def model_size(name: str, mid: int) -> np.ndarray:
    """Real size (m) of a model along its own x, y (up), z axes: ``extents * scale`` of its model_data."""
    with open(os.path.join(objects_dir(name), f"model_data{mid}.json"), encoding="utf-8") as f:
        data = json.load(f)
    return np.asarray(data["extents"], float) * np.asarray(data.get("scale", [1.0, 1.0, 1.0]), float)

#: small graspable objects that a 13 cm deep bin hides: model name -> how instructions call it
SMALL = {"107_soap": "bar of soap", "081_playingcards": "pack of playing cards", "073_rubikscube": "Rubik's cube",
         "112_tea-box": "tea box", "006_hamburg": "hamburger"}
#: the flat ones (2-3 cm): nothing of them shows over a bin's near wall (a Rubik's cube's top does)
FLAT = ("107_soap", "081_playingcards", "006_hamburg")
#: the model ids of each that fit a bin beside its wall (footprint <= 8 cm, height <= 8 cm, flat-bottomed);
#: 113_coffee-box tips over in a bin, so it is not used
MODEL_IDS = {"107_soap": (0, 1), "081_playingcards": (0, 1, 2), "073_rubikscube": (1, 2), "112_tea-box": (1, 3),
             "006_hamburg": (0, 4)}
#: RoboTwin's desk trash bin: ids 0 and 3 are about 15 x 15 cm and 13-14 cm deep (model_data has a scale)
BIN = "063_tabletrashbin"
BIN_IDS = (0, 3)
BIN_HALF_XY = (0.07, 0.07)
#: half the free width inside a bin, and the gap left between an object and the wall it is put against
BIN_INNER_HALF = 0.065
WALL_GAP = 0.008


def model_id(name: str) -> int:
    ids = MODEL_IDS.get(name) or get_available_model_ids(name)
    return int(np.random.choice(ids)) if ids else 0


def model_bottom(name: str, mid: int) -> float:
    """Height (m) of a model's lowest point above its origin, standing upright (model y up): usually <= 0."""
    with open(os.path.join(objects_dir(name), f"model_data{mid}.json"), encoding="utf-8") as f:
        data = json.load(f)
    scale = data.get("scale", [1.0, 1.0, 1.0])
    return float((data["center"][1] - data["extents"][1] / 2) * scale[1])


def footprint(name: str, mid: int) -> tuple[float, float, float]:
    """World x, world y and height (m) of a model standing upright (``UPRIGHT`` maps model z, x, y to them)."""
    e = model_size(name, mid)
    return float(e[2]), float(e[0]), float(e[1])


def bins_in_a_row(task, n: int, y=(0.0, 0.06), span: float = 0.27) -> list:
    """``n`` identical static desk bins side by side across the table."""
    xs = np.linspace(-span, span, n) if n > 1 else np.array([0.0])
    y0 = float(np.random.uniform(*y))
    bid = int(np.random.choice(BIN_IDS))
    bins = []
    for x in xs:
        pose = sapien.Pose([float(x + np.random.uniform(-0.01, 0.01)), y0, TABLE_Z], UPRIGHT)
        b = create_actor(task, pose=pose, modelname=BIN, convex=True, is_static=True, model_id=bid)
        task.prohibit(b, padding=0.02)
        bins.append(b)
    return bins


def drop_in(task, container, modelname: str, dx: float = 0.0, dy: float = 0.0, dz: float = 0.015,
            mid: int | None = None, near_wall: bool = False, inner_half: float = BIN_INNER_HALF):
    """An object placed just above the inside bottom of a container (it settles during the stability check).

    Its long side is turned along x. With ``near_wall`` it is put against the container's near wall (towards
    the robot, ``dy`` is then computed from the container's free half width ``inner_half``), where the wall
    hides it from the head camera."""
    mid = model_id(modelname) if mid is None else mid
    wx, wy, _ = footprint(modelname, mid)
    q = UPRIGHT
    if wy > wx:
        q, wx, wy = quat_mul(quat_z(np.pi / 2), UPRIGHT), wy, wx
    if near_wall:
        dy = -(inner_half - wy / 2 - WALL_GAP)
    p = container.get_pose().p
    pose = sapien.Pose([float(p[0] + dx), float(p[1] + dy), TABLE_Z + dz], q)
    return create_actor(task, pose=pose, modelname=modelname, convex=True, model_id=mid)


def inside_xy(obj, container, half_xy=BIN_HALF_XY) -> bool:
    p, c = obj.get_pose().p, container.get_pose().p
    return bool(abs(p[0] - c[0]) < half_xy[0] and abs(p[1] - c[1]) < half_xy[1])


def create_scaled(task, pose, modelname: str, mid: int, scale, body: str = "dynamic", convex: bool = True):
    """An existing RoboTwin model built at a scale of our choosing (``create_actor`` always uses the scale in
    its model_data) and as a ``dynamic``, ``static`` or ``kinematic`` body. Same files, same Actor wrapper."""
    from pathlib import Path

    from robotwin.envs.utils.actor_utils import Actor
    from robotwin.envs.utils.create_actor import get_glb_or_obj_file, preprocess

    scene, pose = preprocess(task, pose)
    modeldir = Path(objects_dir(modelname))
    files = {}
    for kind in ("collision", "visual"):
        f = get_glb_or_obj_file(modeldir / kind, mid) if (modeldir / kind).exists() else ""
        files[kind] = f if f != "" and f.exists() else get_glb_or_obj_file(modeldir, mid)
    scale = [float(s) for s in (scale if np.ndim(scale) else (scale, scale, scale))]
    data_file = modeldir / f"model_data{mid}.json"
    data = json.loads(data_file.read_text()) if data_file.exists() else None
    if data is not None:
        data["scale"] = scale
    builder = scene.create_actor_builder()
    builder.set_physx_body_type(body)
    if convex:
        builder.add_multiple_convex_collisions_from_file(filename=str(files["collision"]), scale=scale)
    else:
        builder.add_nonconvex_collision_from_file(filename=str(files["collision"]), scale=scale)
    builder.add_visual_from_file(filename=str(files["visual"]), scale=scale)
    entity = builder.build(name=modelname)
    entity.set_pose(pose)
    return Actor(entity, data)


def set_friction(actor, friction: float) -> None:
    """Static and dynamic friction of all of an actor's collision shapes."""
    entity = getattr(actor, "actor", actor)
    body = entity.find_component_by_type(sapien.physx.PhysxRigidBaseComponent)
    material = sapien.physx.PhysxMaterial(float(friction), float(friction), 0.0)
    for shape in body.get_collision_shapes():
        shape.set_physical_material(material)
