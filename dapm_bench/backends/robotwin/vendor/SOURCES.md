# Vendored demo helpers

Snapshot copies of files from the hand-built demo tasks that the templates need, so that a change to a demo task
never changes a template's scene. Only their relative imports were rewritten to absolute `dapm_bench.tasks.*`
imports. When a source changes, re-copy it and update its row.
Oracle primitive cells (`dapm_bench/oracles/areas/prim_*.py`) copied from demo oracles are listed too; each copied
function names its source in its docstring.

| copy | source | sha256 of the source | date |
|---|---|---|---|
| `vendor/_cabinet.py` | `dapm_bench/tasks/_cabinet.py` | `c6a38010d3cd2a32f6a964c968bf0e0e434087ff7b79a71b533e538003489a30` | 2026-11-24 |
| `oracles/areas/prim_drawer.py` (drawer cell, adapted: a place's pull facts are under `pull`) | `dapm_bench/oracles/drawer_fetch.py` | `966be66cdf426ebe27d2462331695a2745d8587e1fcdb1b5739733fcc9945697` | 2026-11-24 |
| `oracles/areas/prim_core.py` (`go_by`, `first_ok`) | `dapm_bench/oracles/pull_tray_retrieve.py` | `ca4bf5c50d60c021696953432ee9b1b18e10720911eb65c9e6b78833d7746830` | 2026-11-24 |
| `oracles/areas/prim_core.py` (`first_reachable`) | `dapm_bench/oracles/act_on_state.py` | `67f559621ca7333ab15f230c3925470afc465ba08713f3dab31d06e7c95a2cfa` | 2026-11-24 |
| `oracles/areas/prim_core.py` (`approach`, `clock`, `wait_until`, `pick_low`) | `dapm_bench/oracles/shell_game.py` | `8d33c654c1893f936407e4c081a3f5d909b58549246362b276893a7d752baf9e` | 2026-11-24 |
| `oracles/areas/prim_core.py` (`close_grip`) | `dapm_bench/oracles/buried_in_basket.py` | `76882d82119e0f0063f6fe304f043fc8ac589675cd94ad7560770ee6a9c4d4c6` | 2026-11-24 |
| `oracles/areas/prim_core.py` (`reachable`, `grasp_rotation`, `look_at`) | `dapm_bench/oracles/drawer_fetch.py` | `966be66cdf426ebe27d2462331695a2745d8587e1fcdb1b5739733fcc9945697` | 2026-11-24 |
| `oracles/areas/prim_drawer.py` (`_pick_in_drawer`: pitches, margin, front clearance) | `dapm_bench/oracles/in_drawer_pick.py` | `1314f1234d8ea95a00908c0d00903ecaef4c85d4350b16f2e75b16ecd0310a7f` | 2026-11-24 |
| `oracles/areas/prim_cups.py` (`lift_cup`, `put_cup_down`) | `dapm_bench/oracles/shell_game.py` | `8d33c654c1893f936407e4c081a3f5d909b58549246362b276893a7d752baf9e` | 2026-11-24 |
| `oracles/areas/prim_tray.py` (the hook-and-pull loop, `pick_off_tray`) | `dapm_bench/oracles/pull_tray_retrieve.py` | `ca4bf5c50d60c021696953432ee9b1b18e10720911eb65c9e6b78833d7746830` | 2026-11-24 |
| `vendor/_detail.py` | `dapm_bench/tasks/_detail.py` | `f6c5d27a33e94f2d33dfe65294b17ab136400742c2784839fdd80d12799a43f8` | 2026-11-24 |
| `oracles/areas/prim_insert.py` (grasp across, turn level, lean correction, lower and release) | `dapm_bench/oracles/pen_into_cup.py` | `2533a423357cc99edac08b8149e1e8f1515769d5750f09a29114dca19cdd1fdf` | 2026-11-24 |
