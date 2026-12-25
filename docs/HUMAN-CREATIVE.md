# Creative human build

`software_factory/human_creative.py` draws one fictional adult and photographs them with the C path
tracer in `native/rattle_pt`. It builds on `human_opus56` and leaves that build's pictures unchanged
apart from float rounding. Standard library only; the tracer needs a C compiler.

```bash
python3 -m software_factory.human_creative --view portrait --room loft --quality final --out OUT
python3 -m software_factory.human_creative --view three_quarter --quality match --out OUT
python3 -m software_factory.human_creative --view portrait --room loft --out OUT --set crop_top_mm=30
```

Without `--room`, `front`, `three_quarter` and `profile` use the `human_opus56` camera and studio light,
so pictures compare like for like. `portrait` is a headshot from 1.5 m. `--set` passes one kernel option for an experiment. Exit code 1 means the time budget was missed.

| Quality | Size | Budget |
|---|---|---|
| `preview` | 360x450 | 30 s |
| `proof` | 720x900 | 95 s |
| `match` | 720x900 | 120 s, what the `human_opus56` finals had |
| `final` | 720x900 | 240 s |

## Where things come from

| Part | Source |
|---|---|
| Face shape | USC-ICT FaceKit scan components (MIT), one random draw of 50 weights in `IDENTITY` |
| Skin paint | CC0 MakeHuman texture, carried to the new head by `rattle_pt --bake` |
| Room light and backdrop | Poly Haven panoramas (CC0) |
| Hair, brows, lashes, stubble, shirt, eyes, pores | Generated here |

Outside files are read from `hidden_files/opus56-creative/external` under the goal folder, or from
`RATTLE_HUMAN_EXTERNAL`. `provenance()` lists each one with its licence and hash.

## How it fits together

- **Two coordinate spaces.** Hairline, beard, brows, creases and moles are defined once on a reference
  head. A thin-plate warp through 72 landmark pairs finds the same spot on any drawn face, while growth
  and shading happen on that face's real surface. Change `IDENTITY` and everything follows.
- **Skin texture never meets the denoiser.** Colour is divided out, the light is smoothed, colour goes
  back in. Shine, hair and backdrop travel in their own buffers.
- **Hair is averaged along each strand only** (`comb_px`). More samples and stronger clumping did not
  turn wool into strands; this did, at no extra cost.
- **The person is cached** under `~/.cache/software-factory/opus56/creative`. Editing the code between
  the landmark table and the light section rebuilds it, which takes 30 s to 3 minutes.

## Limits

No claim of photorealism. `write_receipt()` records pixel gates, budgets and hashes; whether the picture
passes as a photograph is decided by a person looking at it.
