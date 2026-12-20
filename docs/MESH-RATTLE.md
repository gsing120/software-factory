# Rattle Mesh lane

Agent-first 3D modeling as a factory harness lane, converted to Rattle.

## Why

The reel that prompted this showed Sculta (`wrong-nebula/sculta`): headless
Blender's 3D modeling rebuilt for AI agents in a ~1.7 MB pure-Rust binary,
33,330 GitHub stars when checked on Dec 20, 2026. Instead of brittle `bpy`
scripts, an agent writes one pipe line, `box | bevel | shell`, and gets a
watertight model it can export. The repo's own benchmark claims 95.5% vs
79.1% model correctness and 3.49x fewer tokens across 12 models; treat those
as the project's claims, not independently verified here.

Agents need this because 3D is where token-heavy GUI automation breaks:
huge installs, fragile selectors, and no cheap way to prove the output is a
valid solid. A one-line DSL plus a watertight contract makes 3D output
checkable in CI like any other factory work order.

## What we built

`software_factory/mesh.py`, an independent MIT implementation of the idea
around a Rattle contract. Sculta is GPL-3.0, so its code is never copied or
bundled; it stays an optional external engine process for hard CSG.

- Pipe DSL: `box(4, 2, 0.4) | bevel(0.08)`, `box(3, 2, 1.5) | shell(0.12)`,
  plus `cyl`, `sphere`, `cone`, `translate`, `scale`, `pattern_linear`,
  `pattern_radial`.
- Contract check on every eval: watertight manifold edges, positive volume,
  bounding box, triangle budget. Verdict is `win` or `rejected`; exports are
  only written on a win.
- Deterministic binary STL and OBJ export.
- Rattle verdict core scaffolded at `rattle-mesh/src/lib.rt` with `ensures`
  clauses and no proof-forcing escapes. Honest limit: the `.rt` scaffold is
  written in Rattle syntax but not yet compiled by the research-preview
  toolchain, dated `@assumed(review-by: 2027-01-20)` in the contract.
- CSG (`cut`, `union`, `intersect`) and B-rep formats route to the external
  Sculta engine when installed; the built-in lane says so plainly instead of
  faking a boolean.

## Commands

```bash
python3 -m software_factory model demo
python3 -m software_factory model eval 'box(4, 2, 0.4) | bevel(0.08)' --out flange.stl
python3 -m software_factory model eval 'box(3, 2, 1.5) | shell(0.12)' --json
python3 -m software_factory model plan --repo .
python3 -m software_factory model doctor
```
