# Contract: rattle forge3d (3D without Blender)

## Requires
- effects: none (pure Python 3.11+ standard library, zero third-party deps, no network).
- Inspiration only, researched 2026-12-20 via `gh api`: wrong-nebula/sculta
  (33,616 stars, GPL-3.0, external engine only, never copied or bundled),
  wrong-nebula/jolteon (285 stars, MIT), wrong-nebula/hullyeah (122 stars,
  dual MIT/Apache-2.0 per its LICENSE file; GitHub API reports NOASSERTION),
  wrong-nebula/bonedry (186 stars, MIT). No code is copied from any of them;
  shipped code is this repo's MIT implementation reusing mesh.py, rigging.py,
  and optionally render.py/materials.py.
- Input meshes are triangle soups or watertight solids; CSG resolution is an
  explicit integer in [4, 96] so the approximation pitch is never hidden.

## Ensures
- Pipe DSL: `eval_forge_pipe` extends mesh.py primitives/transforms with
  `cut/union/intersect/xor(inner_pipe[, resolution])`, `weld`, `cleanup`,
  `fill_holes`, `decimate`, `ground`, `center`, `normalize`, `twist`,
  `taper`, `bend`; nested pipes parse with balanced parentheses.
- Cleanup/repair: grid-quantized weld, degenerate and duplicate-face removal,
  centroid-fan hole filling, unused-vertex compaction, and outward winding
  repair, each counted in a before/after report; a box with a face removed
  repairs to watertight with its exact volume restored.
- CSG: voxel/SDF-grid boolean (scanline occupancy, chamfer signed distance,
  sign algebra union=min / intersect=max / cut=max(a,-b)) returns a
  watertight, outward-oriented mesh whose voxel volume is reported next to
  the exact input volumes; box-minus-cylinder at resolution 24 yields
  genus 1 and volume within 2% of the analytic value.
- Semantic selectors: top/bottom/sides/front/back/left/right/horizontal
  faces and vertical/horizontal/top_rim/bottom_rim/outer_rim/boundary edges
  resolve by geometry, never by fragile integer indices.
- Transactions: `ForgeDocument.apply` rolls back on exception or contract
  rejection, snapshots are SHA-256 content-hashed, undo/redo/restore/diff
  restore exact prior hashes.
- Rig/animate: humanoid auto-rig (65 bones, geodesic weights) and chain
  auto-rig (inverse-distance weights) produce validated top-4 weights;
  posing uses dual-quaternion skinning; animation clips interpolate
  wrap-aware euler keyframes, support clamp/loop/pingpong, and bake to
  distinct posed frames; two-bone IK is analytic with zero segment error.
- Renderer proof: `render_proof` checks 9 named invariants (nonempty
  foreground, coverage range, finite depth, triangles drawn, shading
  variance, silhouette in frame, deterministic hash, watertight input,
  outward input) over deterministic fast previews and emits a contact-sheet
  hash; a win requires all 9.
- Export: GLB (with rig joints/weights/skeleton when supplied), OBJ, and STL
  reuse the mesh.py exporters and report byte size plus SHA-256.
- Bench: `bench_forge3d` hash weld matches the naive O(V^2) weld with
  byte-identical vertices/triangles and a measured median speedup > 1x, or
  the verdict is rejected.
- Inventory: `completeness_inventory` lists every inspiration feature as
  implemented, partial, or not_claimed with the honest gap named.
- The verdict core is written in Rattle (rattle-forge3d/src/lib.rt) with
  ensures clauses only, mirrored by `forge3d_is_win` at runtime.

## Failure modes
- Empty CSG result, unknown selector/op/view/rig/clip, unbalanced pipe
  parentheses, or out-of-range resolution/size: clear ValueError, no partial
  state (document transactions roll back).
- Non-watertight or inward input to render proof: invariants fail by name,
  verdict rejected, pixels never fabricated.
- Decimation is vertex-clustering, not QEM: volume loss is reported, UVs are
  not preserved, and the result is never presented as QEM output.

## Assumptions
- CSG is resolution-bound voxel approximation, not exact B-rep; exact CSG
  remains the external Sculta engine's job across a process boundary.
- Fast preview is an orthographic z-buffer proof lane, not a path tracer;
  render.py is the full PBR lane and no GPU backend is claimed.
- No cloth/XPBD, swept CCD, UV atlas, or convex decomposition is claimed.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by
  the research-preview toolchain; the Python mirror enforces the predicate.
