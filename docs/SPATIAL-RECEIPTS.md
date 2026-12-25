# Spatial receipts, assembly kernel and show floor

Three modules that turn "the 3D looks right" into numbers that can fail.

```bash
python3 -m software_factory showfloor        # writes docs/examples/showfloor.html
```

That command runs the real demo, measures the gear train, and writes one offline
page (WebGL2, no network). Open the file in any current browser.

## `spatial_receipts.py`

| Question | Call | Unit |
|---|---|---|
| Does the outline match? | `mask_iou(a, b)` | 0 to 1 |
| Are the landmarks in place? | `landmark_error(pred, ref, camera=...)` | px and mm |
| Is the subject framed? | `framing(mask)` | fractions of the image |
| How much of each part is hidden? | `occlusion(parts, camera)` | fraction |
| Do two solids touch or overlap? | `clearance(a, b)` | mm |
| Is everything held up and balanced? | `support_report(parts)` | mm of margin |
| Volume, mass, centroid | `mass_properties(mesh)` | mm3, g, mm |

```python
from software_factory.spatial_receipts import Tolerances, build_spatial_receipt, verify_spatial_receipt

receipt = build_spatial_receipt(parts, Tolerances(max_penetration_mm=0.0, require_supported=True), ground_z=0.0)
receipt["verdict"]                                         # "pass" or "reject"
verify_spatial_receipt(receipt)                            # seal and gate arithmetic
verify_spatial_receipt(receipt, parts=parts, ground_z=0.0) # measure again too
```

Pass the same measuring arguments when you verify with `parts`.

- A limit with no measurement behind it fails.
- Re-hashing an edited verdict fails, because the checks are recomputed from the
  measurements. Forged measurements that agree with each other are only caught
  when you verify with `parts`.
- A receipt without a signing key proves integrity, not authorship.
- A gear-train receipt is judged against the limits in `assembly.py`, never against
  limits written in the receipt. `train_receipt(signing_key=...)` signs it.

Limits of the method: gaps are exact for the triangle meshes, not for the curves
they approximate. Penetration depth is a sampled lower bound. Pairs marked
`exact: false` carry the distance between bounding boxes, which is never larger
than the true gap.

## `assembly.py`

Parts have connectors. Mates (`Coaxial`, `Planar`, `Distance`, `Angle`,
`GearMesh`) relate them, and `Assembly.solve` finds all poses together. A set of
mates that cannot hold raises an error naming the worst one. `mobility()` counts
the freedoms left. `exploded()` derives the exploded view from the mates.

The planetary train has an 18-tooth sun, three 27-tooth planets and a fixed
72-tooth ring at module 2. `verify_train` checks it three ways:

1. Arithmetic: ratio 1 + 72/18 = 5, equal planet spacing, contact ratio.
2. Kinematics: turn the sun and let the solver find the carrier.
3. Geometry: across one full sun tooth pitch, measure overlap between the solids
   and the free play between the flanks of all six meshing pairs.

Undercut gears, uneven planet spacing, a planet out of phase and a wrong ring are
all rejected in `tests/test_assembly.py`.

## `showfloor.py`

The dial is the planet carrier, so each move between stations is an index of the
verified train. Each attempt is one workpiece. It stops at the first gate that
fails and goes to the red tray.

From the run: orders, attempts, gates, exit codes, durations, failure text, model
routes and receipts. The browser recomputes each receipt's SHA-256 from the bytes
that were hashed; "Change one gate result" shows the check failing. The page carries
no signature, so this shows the bytes are unaltered, not who wrote them.

Not literal: the pace, the spacing, and orders 1 and 2 loading one after the
other when the engine started them together. The demo uses the mock runner, so
coders are scripted and token counts are estimates. Git, gates and receipts are real.

Keys: space plays, arrows on the scrub bar step, Home and End jump, `e` explodes.
On the canvas, arrows orbit, `+` and `-` zoom, `0` resets. With reduced motion on,
the page opens paused at the first rejection.
