"""A row of tall occluders standing side by side across the table, faces towards the robot: a reusable hider
(``_components.Hider``), one slot per occluder, the slot being the strip of table right behind it.

The occluders are RoboTwin's books (043_book) stood on edge and scaled to a width of our choosing; they are given a
book's mass, so one arm can lift one by its top edge (pitch 90, fingers closing across its thickness). With wide
gaps a camera can look between them (reveal "look"); with narrow ones an occluder must be moved (reveal "move"):
lifted a little, carried towards the robot and set down to one side (:meth:`OccluderRow.reveal_info`).
"""

from __future__ import annotations

import numpy as np
import sapien

from ._components import Slot
from ._scene import create_scaled, footprint, model_size, model_size_raw
from .base import TABLE_Z, UPRIGHT, quat_mul, quat_z

BOOK = "043_book"
#: model id -> (quaternion standing it on edge, face towards -y; the model axis that becomes the width (x)),
#: id 0: 16.2 wide x 21.5 tall x 5.3 thick as made; id 1: 30.4 x 20.5 x 3.6 as made, stood on its short edge
BOOKS = {0: ([1.0, 0.0, 0.0, 0.0], 0), 1: ([0.70710678, 0.0, -0.70710678, 0.0], 2)}
BOOK_MASS = 0.35                  # kg: a hardback (the default density would make it ~2 kg)
#: an occluder counts as moved (its slot revealed) once its centre is this far from where it stood
MOVED_M = 0.06
#: and as standing while it tilts less than this
STANDING_DEG = 15.0


class OccluderRow:
    """``n`` books standing in a row centred on world ``x0``, their faces at ``y`` (the row's front), ``gap``
    (m) between neighbours; ``widths`` (m) per book, ``ids`` the book model per book. Builds them at once."""

    kind = "occluder"

    def __init__(self, task, n: int, x0: float, y: float, gap: float, widths, ids, reveal: str = "move"):
        self.task, self.reveal = task, reveal
        self.gap = float(gap)
        self.books, self.start, self.sizes = [], [], []
        total = float(sum(widths)) + gap * (n - 1)
        x = x0 - total / 2
        for k in range(n):
            mid = int(ids[k])
            q, width_axis = BOOKS[mid]
            raw = model_size_raw(BOOK, mid)
            s = float(widths[k]) / raw[width_axis]
            scale = (s, s, s)
            book = create_scaled(task, sapien.Pose([0, 0, TABLE_Z + 0.3], q), BOOK, mid, scale)
            body = book.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
            body.set_mass(BOOK_MASS)
            # stand it with its bottom on the table, its front face at y, its left side at x
            v = task.world_vertices(book)
            lo, hi = v.min(axis=0), v.max(axis=0)
            p = np.asarray(book.actor.get_pose().p, float)
            shift = np.array([x - lo[0], y - lo[1], TABLE_Z + task.table_z_bias + 0.001 - lo[2]])
            book.actor.set_pose(sapien.Pose((p + shift).tolist(), q))
            task.remember_up(book)
            self.books.append(book)
            self.sizes.append(hi - lo)                     # width (x), thickness (y), height (z)
            self.start.append(np.asarray(book.actor.get_pose().p, float))
            x += float(widths[k]) + gap
        self.items: dict[int, object] = {}

    # -- geometry ----------------------------------------------------------------------------------------
    def box(self, k: int) -> dict:
        return self.task.box(self.books[k])

    def freeze_start(self) -> None:
        """Remember the books' boxes as they stand now (call after the scene has settled)."""
        self._boxes0 = [self.box(k) for k in range(len(self.books))]
        self.start = [np.asarray(b.actor.get_pose().p, float) for b in self.books]

    # -- the Hider interface -------------------------------------------------------------------------------
    def slots(self) -> list[Slot]:
        out = []
        for k in range(len(self.books)):
            b = self.box(k) if not hasattr(self, "_boxes0") else self._boxes0[k]
            lo, hi = b["min"], b["max"]
            region = {"min": [lo[0], hi[1], lo[2]], "max": [hi[0], hi[1] + 0.09, lo[2] + 0.08]}
            out.append(Slot(name=f"behind book {k}", region=region, reveal=self.reveal,
                            capacity_m=(hi[0] - lo[0] - 0.02, 0.09, 0.08), meta={"book": k}))
        return out

    def put(self, slot: int, modelname: str, model_id: int, dx: float = 0.0):
        """The object standing on the table right behind book ``slot``, flush against its back (``dx`` along
        the row from the book's centre); its long side along x."""
        from robotwin.envs.utils import create_actor

        b = self.box(slot)
        wx, wy, _ = footprint(modelname, model_id)
        q = UPRIGHT
        if wy > wx:
            q, wx, wy = quat_mul(quat_z(np.pi / 2), UPRIGHT), wy, wx
        x = b["center"][0] + dx
        y = b["max"][1] + wy / 2 + 0.004
        item = create_actor(self.task, pose=sapien.Pose([float(x), float(y), TABLE_Z + 0.002], q),
                            modelname=modelname, convex=True, model_id=model_id)
        # rest it on the table (its origin need not be at its bottom)
        v = self.task.world_vertices(item)
        p = np.asarray(item.actor.get_pose().p, float)
        p[2] += TABLE_Z + self.task.table_z_bias + 0.001 - v[:, 2].min()
        p[1] += (b["max"][1] + 0.003) - v[:, 1].min()
        item.actor.set_pose(sapien.Pose(p.tolist(), q))
        self.items[slot] = item
        return item

    def moved(self, k: int) -> float:
        """How far (m, in x and y) book ``k`` is from where it stood."""
        p = np.asarray(self.books[k].actor.get_pose().p, float)
        return float(np.hypot(*(p[:2] - self.start[k][:2])))

    def standing(self, k: int) -> bool:
        return self.task.tilt_deg(self.books[k]) < STANDING_DEG

    def hidden(self, slot: int) -> bool:
        return self.moved(slot) < 0.01 and self.standing(slot)

    def revealed(self, slot: int) -> bool:
        return self.moved(slot) >= MOVED_M or not self.standing(slot)

    def reveal_info(self, slot: int) -> dict:
        """Lift the book by its top edge (fingers across its thickness), carry it towards the robot and to the side
        of the arm that holds it, set it down there."""
        b = self.box(slot)
        c = b["center"]
        return {"grasp": [c[0], c[1], b["max"][2] - 0.025], "pitch": 90, "yaw": 90, "lift": 0.05,
                "motion": [0.0, -(b["max"][1] - b["min"][1]) - 0.07, 0.0], "height": b["max"][2] - b["min"][2],
                "reveal": self.reveal}

    def entity_ids(self) -> list[int]:
        return [i for b in self.books for i in self.task.entity_ids(b)]

    def oracle(self) -> dict:
        return {"books": [self.box(k) for k in range(len(self.books))],
                "tilt_deg": [self.task.tilt_deg(b) for b in self.books],
                "moved_m": [self.moved(k) for k in range(len(self.books))]}
