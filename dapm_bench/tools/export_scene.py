"""An episode exported for a web viewer: the scene's meshes once, and every body's pose over time.

    python -m dapm_bench.tools.export_scene SERVER_DIR --out DIR [--hz 15] [--max-texture 512]

SERVER_DIR is a job's ``server`` folder with ``state.npz`` (the server's ``--state-hz``). The scene is rebuilt
from ``result.json``'s task, seed and tier, and the log's frames are put back on it (sim/replay.py). Writes:

- ``scene.glb``: every rendered body but the ground, its geometry in the body's own frame; the nodes of body
  ``i`` are named ``b<i>_<k>``. World frame: SAPIEN's (z up, metres). No normals: the viewer computes them. Vertex
  colours (dense textured meshes, baked) are sRGB and come without a material: the viewer converts them and makes
  them non-metallic.
- ``track.bin``: the poses of the bodies that move, frame after frame, as little-endian int16: x, y, z in units of
  ``POS_UNIT_M`` and the quaternion w, x, y, z times ``QUAT_SCALE``, kept sign-continuous for interpolation.
- ``scene.json``: the frames' times, the bodies (name, whether it moves, the pose of those that do not) and the
  packing constants.

Run in the RoboTwin venv. Untextured meshes (the robot's) are decimated to ``--ratio`` of their triangles
(``--ratio-moving`` for the bodies that move) with open3d when it is installed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

POS_UNIT_M = 1e-4          # positions in tenths of a millimetre: int16 covers +-3.27 m
QUAT_SCALE = 32767
SKIP = ("ground",)         # the viewer draws its own floor


# -- pure parts ------------------------------------------------------------------------------------------------
def frame_steps(n: int, step: int) -> list[int]:
    """Every ``step``-th frame of ``n``, and the last one."""
    keep = list(range(0, n, max(1, int(step))))
    if keep[-1] != n - 1:
        keep.append(n - 1)
    return keep


def continuous_quats(poses: np.ndarray) -> np.ndarray:
    """``poses`` (frames, bodies, 7: x y z qw qx qy qz) with each quaternion's sign chosen to agree with the frame
    before, so that interpolating between frames takes the short way."""
    out = np.array(poses, dtype=float, copy=True)
    for f in range(1, out.shape[0]):
        flip = np.sum(out[f, :, 3:] * out[f - 1, :, 3:], axis=-1) < 0
        out[f, flip, 3:] *= -1
    return out


def moving_mask(poses: np.ndarray, tol_m: float = 1e-4, tol_q: float = 1e-4) -> np.ndarray:
    """Which bodies move at all over the frames."""
    p, q = poses[..., :3], poses[..., 3:]
    dp = np.abs(p - p[:1]).max(axis=(0, 2))
    dq = np.minimum(np.abs(q - q[:1]), np.abs(q + q[:1])).max(axis=(0, 2))
    return (dp > tol_m) | (dq > tol_q)


def mark_gone(poses: np.ndarray, limit_m: float = 3.0) -> tuple[np.ndarray, int]:
    """Frames where a body is farther than ``limit_m`` from the origin on any axis (it fell off the table and
    away) get an all-zero pose: no valid quaternion, which the viewer reads as "not there". Returns the poses
    and how many body-frames were marked."""
    out = np.array(poses, dtype=float, copy=True)
    far = np.abs(out[..., :3]).max(axis=-1) > limit_m
    out[far] = 0.0
    return out, int(far.sum())


def pack_track(poses: np.ndarray) -> bytes:
    p = np.round(poses[..., :3] / POS_UNIT_M)
    if np.abs(p).max(initial=0) > 32767:
        raise ValueError("a position is out of range for the int16 packing (|x| > 3.27 m)")
    q = np.round(np.clip(poses[..., 3:], -1, 1) * QUAT_SCALE)
    return np.concatenate([p, q], axis=-1).astype("<i2").tobytes()


def unpack_track(raw: bytes, frames: int, bodies: int) -> np.ndarray:
    a = np.frombuffer(raw, dtype="<i2").reshape(frames, bodies, 7).astype(float)
    a[..., :3] *= POS_UNIT_M
    a[..., 3:] /= QUAT_SCALE
    return a


# -- the scene's meshes -----------------------------------------------------------------------------------------
def _pose_matrix(pose) -> np.ndarray:
    return np.asarray(pose.to_transformation_matrix(), dtype=float)


def _texture_image(tex, max_size: int):
    """A material's colour texture as a PIL image (from its file, or from the GPU when it was embedded)."""
    from PIL import Image

    if tex is None:
        return None
    img = None
    name = tex.filename or ""
    if name and Path(name).is_file():
        img = Image.open(name).convert("RGBA")
    else:
        try:
            a = np.asarray(tex.download())
        except Exception:
            return None
        if a.dtype != np.uint8:
            a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
        if a.ndim == 2:
            a = a[..., None]
        if a.shape[-1] == 1:
            a = np.repeat(a, 3, axis=-1)
        img = Image.fromarray(a[..., :4] if a.shape[-1] >= 3 else a)
        img = img.convert("RGBA")
    if max(img.size) > max_size:
        img.thumbnail((max_size, max_size), Image.LANCZOS)
    if img.getextrema()[3][0] == 255:     # fully opaque: keep it small as RGB
        img = img.convert("RGB")
    return img


def srgb_to_linear(c):
    c = np.asarray(c, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def flat_color(img, tol: float = 10.0):
    """The colour (0..1 RGB) of a texture that is nearly one colour (every channel's spread under ``tol`` of 255),
    else None."""
    if img is None:
        return None
    a = np.asarray(img.convert("RGB"), dtype=float).reshape(-1, 3)
    if a.std(axis=0).max() >= tol:
        return None
    return a.mean(axis=0) / 255.0


def _array(part, getter: str):
    try:
        a = getattr(part, getter)()
    except Exception:
        return None
    a = None if a is None else np.asarray(a, dtype=float)
    return a if a is not None and a.size else None


MAX_TEXTURED_FACES = 6000      # a textured mesh denser than this is baked to vertex colours and decimated


def simplify(v: np.ndarray, f: np.ndarray, ratio: float, min_faces: int = 200, colors: np.ndarray | None = None,
             max_faces: int = MAX_TEXTURED_FACES):
    """A mesh welded and decimated to about ``ratio`` of its triangles, at most ``max_faces`` (open3d's quadric
    decimation, or vertex clustering where that stalls), with its vertex colours (0..1 RGB) when given: (vertices, faces, colours or None). Returned
    unchanged when open3d is missing or the mesh is already small."""
    try:
        import open3d as o3d
    except ImportError:
        return v, f, colors
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f.astype(np.int32)))
    if colors is not None:
        m.vertex_colors = o3d.utility.Vector3dVector(np.clip(colors, 0, 1))
    m.remove_duplicated_vertices()
    m.remove_degenerate_triangles()
    target = max(min_faces, min(int(len(f) * ratio), max_faces))
    if len(m.triangles) > target:
        m = m.simplify_quadric_decimation(target_number_of_triangles=target)
    if len(m.triangles) > 1.5 * target:       # quadric decimation stalls on non-manifold meshes: cluster instead
        diag = float(np.linalg.norm(np.ptp(np.asarray(m.vertices), axis=0)))
        voxel = diag / 400
        while len(m.triangles) > 1.5 * target and voxel < diag:
            m = m.simplify_vertex_clustering(voxel_size=voxel)
            voxel *= 1.5
    c = np.asarray(m.vertex_colors) if (colors is not None and m.has_vertex_colors()) else None
    return np.asarray(m.vertices), np.asarray(m.triangles, dtype=np.int64), c


def _material(color, m, img=None):
    from trimesh.visual.material import PBRMaterial

    return PBRMaterial(baseColorFactor=(np.clip(color, 0, 1) * 255).astype(np.uint8),
                       metallicFactor=float(np.clip(getattr(m, "metallic", 0.0), 0, 1)),
                       roughnessFactor=float(np.clip(getattr(m, "roughness", 0.8), 0, 1)),
                       baseColorTexture=img, doubleSided=True)


def _shape_meshes(shape, max_texture: int, ratio: float = 1.0):
    """The trimesh meshes of one render shape, in its body's frame. Untextured parts of one colour are merged and
    decimated together; a dense textured part is baked to vertex colours and decimated; other textured parts keep
    their texture."""
    import trimesh

    local = _pose_matrix(shape.local_pose)
    scale = np.asarray(getattr(shape, "scale", None) if getattr(shape, "scale", None) is not None else [1, 1, 1],
                       dtype=float)
    if type(shape).__name__ == "RenderShapeBox":       # parts may be a unit cube that the half sizes scale
        ext = max((np.abs(np.asarray(pt.vertices)).max(initial=0) for pt in shape.parts), default=0)
        if abs(ext - 1.0) < 1e-6:
            scale = np.asarray(shape.half_size, dtype=float)
    out, plain = [], {}
    for part in shape.parts:
        v = np.asarray(part.vertices, dtype=float) * scale
        f = np.asarray(part.triangles, dtype=np.int64)
        if len(v) == 0 or len(f) == 0:
            continue
        v = v @ local[:3, :3].T + local[:3, 3]
        m = part.material
        color = np.asarray(m.base_color, dtype=float)
        img = _texture_image(m.base_color_texture, max_texture)
        uv = _array(part, "get_vertex_uv")
        flat = flat_color(img)
        if flat is not None:                      # a texture of one colour: fold it into the (linear) material colour
            color = color * np.append(srgb_to_linear(flat), 1.0)
            img = None
        if img is not None and uv is not None and len(uv) == len(v):
            if ratio < 1.0 and len(f) > MAX_TEXTURED_FACES:
                rgb = trimesh.visual.color.uv_to_color(np.mod(uv, 1.0), img)[:, :3] / 255.0 * color[:3]
                v2, f2, c2 = simplify(v, f, MAX_TEXTURED_FACES / len(f), colors=rgb)
                cols = None if c2 is None else np.clip(np.round(c2 * 255), 0, 255).astype(np.uint8)
                out.append(trimesh.Trimesh(vertices=v2, faces=f2, vertex_colors=cols, process=False))
            else:
                mesh = trimesh.Trimesh(vertices=v, faces=f, process=False,
                                       visual=trimesh.visual.TextureVisuals(uv=uv, material=_material(color, m, img)))
                mesh.merge_vertices(merge_tex=False, merge_norm=True)
                out.append(mesh)
            continue
        key = tuple(np.round(color, 3))
        plain.setdefault(key, (m, []))[1].append((v, f))
    for key, (m, items) in plain.items():
        offs = np.cumsum([0] + [len(v) for v, _ in items[:-1]])
        v = np.concatenate([v for v, _ in items])
        f = np.concatenate([f + o for (_, f), o in zip(items, offs)])
        if ratio < 1.0:
            v, f, _ = simplify(v, f, ratio)
        out.append(trimesh.Trimesh(vertices=v, faces=f, process=True,
                                   visual=trimesh.visual.TextureVisuals(material=_material(np.array(key), m))))
    return out


def export(server_dir: Path, out_dir: Path, hz: float = 15.0, max_texture: int = 512, ratio: float = 0.1,
           ratio_moving: float = 0.25) -> dict:
    import sapien
    import trimesh

    from dapm_bench.sim.replay import load_state, restore
    from dapm_bench.sim.world import RealtimeTwin, prepare

    server_dir, out_dir = Path(server_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((server_dir / "result.json").read_text())
    data = load_state(server_dir / "state.npz")
    n = len(data["t"])
    keep = frame_steps(n, int(round(float(data["hz"]) / hz)))
    prepare()
    world = RealtimeTwin()
    world.open_task(meta["task"], int(meta["seed"]), meta.get("tier", "easy"))
    world.start("paused")
    scene = world.env.scene
    try:
        with world.scene_lock:
            ents = [e for e in scene.entities if e.name not in SKIP
                    and e.find_component_by_type(sapien.render.RenderBodyComponent) is not None]
            poses = np.zeros((len(keep), len(ents), 7))
            for j, fi in enumerate(keep):
                restore(scene, data, fi)
                for b, e in enumerate(ents):
                    p = e.pose
                    poses[j, b, :3], poses[j, b, 3:] = p.p, p.q
            poses = continuous_quats(poses)
            moving = moving_mask(poses)
            restore(scene, data, 0)
            glb, kept = trimesh.Scene(), []
            for b, e in enumerate(ents):         # the bodies that move are the film's subject: finer meshes
                rb = e.find_component_by_type(sapien.render.RenderBodyComponent)
                r = ratio_moving if moving[b] else ratio
                meshes = [m for s in rb.render_shapes for m in _shape_meshes(s, max_texture, r)]
                if not meshes:
                    continue
                i = len(kept)
                for k, mesh in enumerate(meshes):
                    glb.add_geometry(mesh, node_name=f"b{i}_{k}", geom_name=f"b{i}_{k}")
                kept.append(b)
        bodies = [(ents[b], ents[b].name) for b in kept]
        poses, moving = poses[:, kept], moving[kept]
        (out_dir / "scene.glb").write_bytes(glb.export(file_type="glb", include_normals=False))
        track, gone = mark_gone(poses[:, moving])
        (out_dir / "track.bin").write_bytes(pack_track(track))
        info = {
            "task": meta["task"], "seed": int(meta["seed"]), "tier": meta.get("tier", "easy"),
            "times": [round(float(data["t"][i]), 3) for i in keep],
            "pos_unit_m": POS_UNIT_M, "quat_scale": QUAT_SCALE, "frame": "z up, metres",
            "moving": int(moving.sum()), "gone_frames": gone,
            "bodies": [{"name": name, "moving": bool(moving[b]),
                        **({} if moving[b] else {"pose": [round(float(x), 6) for x in poses[0, b]]})}
                       for b, (_, name) in enumerate(bodies)],
        }
        (out_dir / "scene.json").write_text(json.dumps(info))
        return info
    finally:
        world.close()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("server_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hz", type=float, default=15.0)
    ap.add_argument("--max-texture", type=int, default=512)
    ap.add_argument("--ratio", type=float, default=0.1,
                    help="keep about this share of an untextured mesh's triangles (needs open3d)")
    ap.add_argument("--ratio-moving", type=float, default=0.25, help="the same for the bodies that move")
    args = ap.parse_args(argv)
    info = export(args.server_dir, args.out, args.hz, args.max_texture, args.ratio, args.ratio_moving)
    print(f"{len(info['bodies'])} bodies ({info['moving']} moving), {len(info['times'])} frames -> {args.out}")


if __name__ == "__main__":
    main()
