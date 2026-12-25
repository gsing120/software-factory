# Teacher plate and portrait scoring

Two additions around the `human_opus56` portrait and its C path tracer (`native/rattle_pt`).
Neither edits that module. Standard library only; the tracer needs a C compiler.

## Render a teacher

```bash
python3 -m software_factory.human_teacher teacher.png --width 960 --height 1200 --spp 96 --deadline 600 --exposure 1.25
python3 -m software_factory.human_teacher teacher-blink.png --blink-of teacher.png --spp 96 --exposure 1.25
```

The first command writes a straight-alpha PNG and `teacher.json`. The second closes the eyelids
and re-renders only a strip across the eyes, so framing is identical. Use the same `--exposure`
and `--levels` for both, or the strip will not match.

`teacher.json` tells a 3D scene how to stand the plate up:

| Key | Meaning |
|---|---|
| `height_m` | World height the image spans |
| `crop_bottom_m` | Height above the floor of the bottom edge. Hide this edge behind something or out of frame |
| `eye_y_frac` | Eye line, as a fraction of the image height from the top |
| `px_per_m` | Scale at the subject |
| `facing`, `camera` | He faces screen right; match the scene camera height (1.50 m) |

What is built: the CC0 hm08 body with arms lowered and turned in at the shoulder, a V-neck scrub
top cut from a relaxed shell over that body, neck facing, sleeve hems, a chest pocket, and the
portrait's own skin, eyes and hair.

## Score a portrait

```bash
python3 -m software_factory.human_score portrait.png --view front --out score.json
```

It projects the hm08 mesh through the camera, then measures the picture at each anatomical spot:
iris, mouth line and outline position, silhouette IoU, skin colour by zone, texture at each
physical scale, sclera brightness, catchlights. Differences from the tier-1 reference are ranked,
largest first.

Limits:

- The distance is to another render. It is not a realism score, and lower does not mean more real.
- Render noise counts as texture. Compare pictures with similar sample counts, or use
  `noise_floor(a, b)` on two seeds to see how much of the detail is noise.
- The detectors are checked on the reference (landmarks within 1 mm). With the wrong `--view` the
  command prints `no score` and exits with 2. A head in a different pose is not supported.

## Tests

```bash
python3 -m unittest tests.test_human_score tests.test_human_teacher
```

They skip, visibly, on a machine without the CC0 assets.
