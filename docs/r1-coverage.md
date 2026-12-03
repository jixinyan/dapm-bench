# Coverage report (v1.0 gates)

48 instances; unknowns current_position, location; skills open_close, pick_place

## Areas

### P2: 1 templates, 18 instances
cells: location × open × fetch

| gate | value | threshold | result |
|---|---|---|---|
| cells | 1 | >= 5 | FAIL |
| largest_cell_share | 1.00 | <= 0.5 | FAIL |
| J | — | >= 0.85 | FAIL |
| skills | 2 | >= 3 | FAIL |
| means | 1 | >= 2 | FAIL |
| decisions | 1 | >= 3 | FAIL |
| near_duplicates | 0 | <= 0 | pass |
| vendi_ratio_min | 0.34 | >= 0.5 | FAIL |
| asset_coverage_min | 0.62 | >= 0.6 | pass |
| m0_share | 0.33 | <= 0.2 | FAIL |
| max_fixture_share | 1.00 | <= 0.25 | FAIL |
| min_context_share | 0.44 | >= 0.15 | pass |
| direct_share | 0.56 | <= 0.5 | FAIL |
| min_form_share | 0.44 | >= 0.1 | pass |

### P4: 1 templates, 18 instances
cells: current_position × look_again × fetch

| gate | value | threshold | result |
|---|---|---|---|
| cells | 1 | >= 5 | FAIL |
| largest_cell_share | 1.00 | <= 0.5 | FAIL |
| J | — | >= 0.85 | FAIL |
| skills | 1 | >= 3 | FAIL |
| means | 1 | >= 2 | FAIL |
| decisions | 1 | >= 3 | FAIL |
| near_duplicates | 0 | <= 0 | pass |
| vendi_ratio_min | 0.35 | >= 0.5 | FAIL |
| asset_coverage_min | 0.62 | >= 0.6 | pass |
| m0_share | 0.33 | <= 0.2 | FAIL |
| max_fixture_share | 1.00 | <= 0.25 | FAIL |
| min_context_share | 0.44 | >= 0.15 | pass |
| direct_share | 0.44 | <= 0.5 | pass |
| min_form_share | 0.44 | >= 0.1 | pass |

### P5: 1 templates, 12 instances
cells: location × track × fetch

| gate | value | threshold | result |
|---|---|---|---|
| cells | 1 | >= 5 | FAIL |
| largest_cell_share | 1.00 | <= 0.5 | FAIL |
| J | — | >= 0.85 | FAIL |
| skills | 1 | >= 3 | FAIL |
| means | 1 | >= 2 | FAIL |
| decisions | 1 | >= 3 | FAIL |
| near_duplicates | 0 | <= 0 | pass |
| vendi_ratio_min | 0.45 | >= 0.5 | FAIL |
| asset_coverage_min | 0.75 | >= 0.6 | pass |
| m0_share | 0.00 | <= 0.2 | pass |
| max_fixture_share | 1.00 | <= 0.25 | FAIL |
| min_context_share | 0.50 | >= 0.15 | pass |
| direct_share | 1.00 | <= 0.5 | FAIL |
| min_form_share | 1.00 | >= 0.1 | pass |

## Suite

| gate | value | threshold | result |
|---|---|---|---|
| unknowns_missing | 10 | <= 0 | FAIL |
| skills_missing | 7 | <= 0 | FAIL |
| fetch_share | 1.00 | <= 0.3 | FAIL |
| max_fixture_share | 0.38 | <= 0.15 | FAIL |

## Templates

| template | instances | Vendi | near-duplicates | nearest (min) | asset coverage |
|---|---|---|---|---|---|
| T11@0.1.1 | 18 | 6.18 | 0 | 0.25 | item 0.62 |
| T32@0.1.0 | 18 | 6.22 | 0 | 0.18 | item 0.62 |
| T39@0.1.1 | 12 | 5.39 | 0 | 0.32 | item 0.75 |

Left out of the release set: 38 (T03_choose_by_marking.in_drawer_basket easy: withheld: start state reveals the location (one drawer pre-opened); redesign pending; T03_choose_by_marking.in_drawer_basket hard: withheld: start state reveals the location (one drawer pre-opened); redesign pending; T03_choose_by_marking.in_drawer_box easy: withheld: start state reveals the location (one drawer pre-opened); redesign pending, not ready: feasible, not ready: recheck; T03_choose_by_marking.in_drawer_plate easy: withheld: start state reveals the location (one drawer pre-opened); redesign pending; T03_choose_by_marking.in_drawer_plate hard: withheld: start state reveals the location (one drawer pre-opened); redesign pending; T24_insert.pen_cup easy: blind: mean_compensation 0.5; T24_insert.pen_cup hard: blind: mean_compensation 0.5; T24_insert.pen_end easy: blind: mean_compensation 0.338, blind: side_plus measured 0.33; T24_insert.pen_end hard: blind: mean_compensation 0.338, not ready: deletion; T24_insert.pen_end_deep easy: blind: mean_compensation 0.338, not ready: deletion; T24_insert.pen_end_deep hard: blind: mean_compensation 0.338; T39_track_covered.swaps_plate easy: blind: guess_rate 0.5; T39_track_covered.swaps_plate hard: blind: guess_rate 0.5)
