# Contract: rattle-rune-ui headless declarative UI

## Requires
- effects: none
- A declarative element tree built with row/col/grid/text/button/input/checkbox/slider builders, laid out in a positive viewport.
- Rendering runs on the Python 3.11+ standard library; GPU-optional detection probes hardware/drivers/env and honestly falls back to the CPU raster path (no GPU renderer ships yet, a detected GPU is reported, never claimed as used); no window, network, or third-party dependency is required.

## Ensures
- Layout is deterministic: flex grow, justify, align, gap, padding, and grid fr columns produce identical bounds on every run for the same tree and viewport.
- Headless render produces a valid PNG (stdlib writer, CRC-checked reader) and well-formed SVG with escaped text for the same tree.
- The inspection tree reports every element key, kind, role, label, and bounds, and hit-testing returns the deepest visible element at a point.
- Synthetic mouse, keyboard, text, paste, and wheel events drive focus traversal, text editing, checkbox/switch toggling, slider values, and scroll offsets on a virtual clock.
- Springs integrate stiffness, damping, and mass with substeps and settle exactly on target; animation never re-runs view code per frame.
- The visual gate rejects overflow, contrast failures, duplicate keys, small targets, and screenshot diffs beyond budget; the verdict core is specified in Rattle (rattle-rune-ui/src/lib.rt) and mirrored by the harness.
- Bench output is identical between the memoised/span path and the naive re-measure/per-pixel path before any speedup is reported.

## Failure modes
- Non-positive viewport, unknown element kind, unknown material, or unknown colour: reject with ValueError before rendering.
- Corrupt or unsupported PNG input to the diff: reject with ValueError on CRC, filter, depth, or colour-type checks.
- Overflow, contrast, duplicate-key, or over-budget screenshot diff: verdict rejected, UI cannot ship.

## Assumptions
- CPU rasterisation with a built-in bitmap font stands in for a GPU renderer and real text shaping; GPU detection is probe-only until a real GPU backend lands; completeness_inventory enumerates the gaps honestly.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.
