"""Where the arms can reach on the table, per grasp angle, from HexaShell's IK (the solver agents' goto uses).

    $HEXASHELL_PY -m dapm_bench.tools.reach_map [--table-z 0.741] > docs/reach_map.md

Prints one grid per (arm, pitch, height above the table): '#' reached and clear of the table, '.' not.
x across (left to right), y down the page from the far edge (+y) to the near one (-y, the robot's side).
"""

from __future__ import annotations

import argparse

import numpy as np

from hexashell.benches.robotwin.rig import rig_for
from hexashell.geometry import homogeneous
from hexashell.motion import ik
from hexashell.motion.chain import arm_chain
from hexashell.motion.pose import rotation_of

XS = np.round(np.arange(-0.45, 0.451, 0.05), 2)
YS = np.round(np.arange(0.30, -0.301, -0.05), 2)
#: (pitch, yaw, height of the grasp point above the table top): straight down; tilted; level, pointing +y
POSES = ((90, 0, 0.04), (90, 0, 0.15), (45, 90, 0.06), (45, 90, 0.15), (0, 90, 0.06), (0, 90, 0.15),
         (0, 90, 0.30))


def reachable(chain, pitch, yaw, xyz, start) -> bool:
    sol, _ = ik.solve(chain, homogeneous(rotation_of(pitch, yaw, 0.0), xyz), start)
    return bool(sol.reached and sol.clear)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table-z", type=float, default=0.741)
    ap.add_argument("--task", default="find_in_bins")
    args = ap.parse_args(argv)
    rig = rig_for(args.task, args.table_z)
    print(f"# Reach map (table top z={args.table_z}; x {XS[0]}..{XS[-1]} across, y {YS[0]} (far) .. {YS[-1]} (near) "
          "down; step 5 cm; '#' = IK reaches it clear of the table)\n")
    for pitch, yaw, dz in POSES:
        print(f"## pitch {pitch} yaw {yaw}, {dz * 100:.0f} cm above the table\n")
        print("```")
        print("        left arm                 right arm")
        chains = {arm: arm_chain(arm, rig) for arm in ("left", "right")}
        starts = {arm: np.zeros(6) for arm in chains}
        for y in YS:
            rows = []
            for arm, chain in chains.items():
                rows.append("".join("#" if reachable(chain, pitch, yaw, (x, y, args.table_z + dz), starts[arm])
                                    else "." for x in XS))
            print(f"{y:+.2f}  {rows[0]}  {rows[1]}")
        print("```\n")


if __name__ == "__main__":
    main()
