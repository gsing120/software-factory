# Contract: rattle mesh modeling

## Requires
- The model is one declarative pipe line an agent can write in one turn, for example box(4, 2, 0.4) | bevel(0.1).
- Dimensions are positive finite numbers in one declared unit.
- CSG booleans route to the external Sculta engine process, never copied code.

## Ensures
- Exported mesh is watertight manifold: every edge is shared by exactly 2 triangles.
- Mesh volume is positive and the bounding box matches the pipe dimensions.
- Triangle count stays inside the declared budget for agent token and render cost.
- Export is deterministic: the same pipe line produces byte-identical STL output.
- The verdict core is written in Rattle (rattle-mesh/src/lib.rt) and mirrored by the harness.

## Failure modes
- Non-manifold edges, zero volume, or budget overflow: verdict rejected, no export is trusted.
- Unsupported op in the built-in lane: clear routing error naming the external engine.
- Degenerate dimensions are rejected before meshing.

## Assumptions
- Built-in lane covers primitives, bevel, shell, transforms, and patterns; full B-rep CSG is external.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.
