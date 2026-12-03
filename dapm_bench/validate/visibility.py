"""What a camera sees of the scene, judged with the simulator's own segmentation and geometry.

For the benchmark only (seed validation, metrics): the agents under test never get any of this. Both functions
render under the world's scene lock and clock freeze, so they never move simulated time.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _render(world, name: str):
    if name not in world.cams:
        raise ValueError(f"no camera {name!r} (cameras: {', '.join(world.cams)})")
    cam = world.cams[name]
    cam.take_picture()
    return cam


def visible_pixels(world, cams: Sequence[str], ids: Sequence[int]) -> dict[str, int]:
    """Per camera, the number of pixels showing any of the entities ``ids`` (``per_scene_id``)."""
    wanted = np.asarray(sorted(set(int(i) for i in ids)), dtype=np.int64)
    out = {}
    with world.scene_lock, world.clock.freeze():
        world.env._update_render()
        for name in cams:
            seg = np.asarray(_render(world, name).get_picture("Segmentation")[..., 1]).astype(np.int64)
            out[name] = int(np.isin(seg, wanted).sum()) if wanted.size else 0
    return out


def point_visible(world, cam: str, xyz: np.ndarray, tol_m: float = 0.01) -> bool:
    """Whether the world point ``xyz`` is in the camera's picture with nothing in front of it."""
    with world.scene_lock, world.clock.freeze():
        world.env._update_render()
        return point_in_picture(_render(world, cam), xyz, tol_m)


def point_in_picture(camera, xyz: np.ndarray, tol_m: float = 0.01) -> bool:
    """:func:`point_visible` on the pictures ``camera`` took last (no new render)."""
    pose = np.asarray(camera.get_model_matrix(), float)      # camera to world; looks along -z, +y up
    p = np.linalg.inv(pose) @ np.append(np.asarray(xyz, float), 1.0)
    depth = -p[2]
    if depth <= 1e-6:
        return False
    k = np.asarray(camera.get_intrinsic_matrix(), float)
    u = k[0, 0] * (p[0] / depth) + k[0, 2]
    v = k[1, 2] - k[1, 1] * (p[1] / depth)
    w, h = int(camera.get_width()), int(camera.get_height())
    col, row = int(np.floor(u)), int(np.floor(v))
    if not (0 <= col < w and 0 <= row < h):
        return False
    position = np.asarray(camera.get_picture("Position"))
    alpha = np.asarray(camera.get_picture("Color"))[row, col, 3]   # as HexaShell masks its depth
    if alpha <= 0:   # nothing rendered there: the point is in free view
        return True
    surface = -float(position[row, col, 2])
    return bool(surface >= depth - tol_m)
