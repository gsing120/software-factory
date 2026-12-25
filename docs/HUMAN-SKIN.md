# Skin at full size

`software_factory/human_skin.py` gives the creative human (`docs/HUMAN-CREATIVE.md`) a second skin:
furrows, pores, blood, pigment and oil in real millimetres. Person, camera and light are the creative
portrait's own. The first skin stays the default, so older pictures do not change.

```bash
python3 -m software_factory.human_skin                          # 1440x1800, about 8 minutes
python3 -m software_factory.human_skin --set furrow=0           # one tracer option, for an experiment
python3 -m software_factory.human_skin --set window="400 780 360 210"   # one place of the full frame, 20 s
```

## Why the first skin looked smooth

| Cause | Answer |
|---|---|
| Light left the skin through the smooth mesh normal, so relief shaded only the thin mirror-like layer | Relief shading is a ratio, light on the bumped skin over light on the smooth skin (`relief_light`) |
| The noise filter cannot tell a pore from noise | That ratio has no noise and travels with the colour, which the filter never sees |
| One pixel was 0.37 mm wide, wider than most pores | 0.18 mm per pixel |
| Shine was sampled, so it arrived as grain and was blurred with it | Shine is summed in closed form for the softbox and pre-summed for the room (`sheen.h`) |
| Skin seen edge-on mirrored the room's window as pale flaky bands | The sharp half of the shine turns matt towards the outline (`side` in `rattle_pt.c`) |
| Noise on a square lattice printed a canvas pattern | Gradient noise on a turned lattice (`gnoise`) |
| Texture was dots everywhere | A net of furrows per region, stretched the way skin folds, with follicles where furrows meet (`weave`) |

## What it was aimed at

Three CC0 photographs of unnamed adults from Wikimedia Commons, titled "Bearded man in hoodie (Unsplash)",
"Face portrait (Unsplash)" and "Curly hair and freckles man (Unsplash)". Only statistics were taken: no
pixel, texture or likeness is in the picture or the repository. All were scaled to 0.18 mm per pixel and read
with `human_skin.texture()`.

| Region | grit, <0.1 mm | fine, 0.1-0.45 mm | blotch, 0.8-3 mm | red follows | blue follows | red/green | green/blue |
|---|---|---|---|---|---|---|---|
| forehead | 3.7-4.0 | 6.8-7.3 | 2.4-3.1 | 0.38 | 1.22 | 1.57-1.61 | 1.27 |
| cheek | 1.0-1.2 | 2.9-4.0 | 2.6-3.4 | 0.4-0.8 | 1.2-1.5 | 1.60-1.76 | 1.30 |
| nose | 1.5-4.3 | 4.6-7.6 | - | 0.3-0.4 | 1.0-1.1 | 1.80-1.95 | 1.21-1.28 |

Three faces are a small sample, all lit differently from this portrait. The table shows which way to go; it
does not define real skin. One trial met nearly every forehead number and looked like fish scales, so every
step was also judged by looking.

## Settings

`LOOK` holds them. `furrow`, `pore_depth`, `pore_size` and `peel` multiply sizes written in `skin2.h`;
`relief_shade` and `cavity` set how much relief the light under the skin remembers; `skin_tone`, `blush`,
`mottle` and `freckle` set colour. `BLEMISHES` lists single spots by place on the reference head.

## Limits

No claim of photorealism. `write_receipt()` records settings, hashes, the numbers above for the old and the new
picture, and the pixel gates with their limits untouched. Whether it reads as skin is decided by a person
looking at it.
