# Contract: rattle-scene one-sentence-to-3D

## Requires
- effects: none
- Input is a non-empty one-sentence prompt and an optional skill name from the 7 supported skills (teardown, anatomy, factory-skill, machine, tinycharts, seecode, anima).
- Rendering runs exclusively on the Python 3.11+ standard library with zero external network or CDN dependencies.

## Ensures
- Routing is deterministic: the same sentence always resolves to the same skill and defaults to teardown when unmatched.
- Generated SVG is well-formed XML with viewBox="0 0 800 480" and contains explicit CSS @keyframes or SMIL animation elements.
- Generated HTML5 viewer embeds the SVG inline with interactive controls and zero external http:// or https:// script, link, or stylesheet URLs; any external URL is rejected under default deny.
- All user-supplied prompt text is HTML/XML escaped prior to embedding so hostile markup cannot inject executable scripts.
- Every 3D skill (teardown, anatomy, factory-skill, machine, anima) constructs a composite Mesh verified watertight with positive volume and triangle count within budget by check_mesh_contract; any non-watertight or zero-volume mesh is rejected.
- Every rendered scene emits an offline-verifiable SHA-256 receipt checked via constant-time digest comparison; tampered receipts are rejected under default deny.
- The verdict core is specified in Rattle (rattle-scene/src/lib.rt) and mirrored by the harness.

## Failure modes
- Empty prompt or unknown explicit skill: reject with ValueError before rendering.
- Non-watertight 3D mesh, zero volume, or triangle budget overflow: verdict rejected, scene cannot ship.
- External CDN URL detected in SVG or HTML: verdict rejected, offline_safe=False.
- Receipt digest or HMAC signature mismatch: verify_scene_receipt returns False with diagnostic errors.

## Assumptions
- Built-in lane renders deterministic isometric animated SVG, interactive HTML5 viewer, and contract-checked watertight composite meshes without WebGL or third-party engines.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.
