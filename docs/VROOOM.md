# VROOOM: an optional software-Vulkan lane

VROOOM (google/vrooom) is licensed under Apache-2.0. Not vendored; used only if installed.

Google VROOOM (google/vrooom) is described by its developers as a Vulkan 1.4 software driver in Rust
with a Cranelift JIT for SPIR-V. It is not Khronos CTS-certified. Its conformanceVersion is reported
as 0.0.0.0, and the CTS figures (about 961k passed, about 70% unsupported, zero driver failures) are
developer-reported.

Nothing here needs it. A machine without it gets the answer `absent`, and `sf check` never looks.

## Commands

```bash
python3 -m software_factory render vrooom doctor            # what is there (exit 0 in every state)
python3 -m software_factory render vrooom doctor --probe    # ask the driver who it is
python3 -m software_factory render vrooom doctor --require  # exit 3 unless ready
python3 -m software_factory render vrooom bench --out /tmp/vk
python3 -m software_factory render vrooom frame --out frame.png
```

## Three levels, and what each proves

| Level | What happens | What it proves | What it does not prove |
|---|---|---|---|
| 0 | The ICD manifest is found, parsed and hashed. No native code | A driver is installed where the loader could find it | That it loads |
| 1 | A child process asks the driver for its name and versions | The loader can start this driver | That it executes commands |
| 2 | The child clears an offscreen image, copies it to a buffer and reads it back (`clear_readback`) | The driver executes commands and returns the right bytes, the same each run | Anything about shaders or SPIR-V |

`clear_readback` is not a render of the factory's scene and is never called one. Drawing the scene
(`scene_raster`) needs the frame helper below, which the factory does not ship.

States: `absent`, `manifest_invalid`, `library_missing`, `loader_missing`, `detected_unprobed`,
`probe_failed`, `probe_timeout`, `probe_crashed`, `mismatch`, `ready`. `mismatch` means the manifest
was meant to be VROOOM but another driver answered.

## Where the driver is looked for

In order: `SF_VROOOM_ICD` (an exact manifest path), `VK_DRIVER_FILES`, `VK_ICD_FILENAMES`,
`VK_ADD_DRIVER_FILES`, `SF_VK_ICD_DIRS`, then the standard `vulkan/icd.d` folders. Without
`SF_VROOOM_ICD`, a manifest is taken for VROOOM when its file name or `library_path` contains
`vrooom`. Windows registry discovery is not supported.

The child process gets the parent's environment without any `VK_*` variable and without tokens or
signing keys, then `VK_DRIVER_FILES` and `VK_ICD_FILENAMES` pinned to the one manifest and layers
disabled. A driver crash or hang ends the child, not `sf`.

## Building VROOOM

Copied from the upstream README at commit `9f8a8e7e1f6d36464f3dc51580e00931a87dac61` (read
2026-12-25). Check the upstream page for the current steps.

Prerequisites: a Rust toolchain, `clang`, `wayland-scanner`, `wayland-protocols`, `libwayland-dev`,
`libxcb1-dev`, `libxcb-shm0-dev`.

```bash
git clone https://github.com/google/vrooom && cd vrooom
cargo build --workspace --release

sed -e "s|@LIBRARY_PATH@|$PWD/target/release/libvulkan_vrooom.so|g" \
    -e "s|@API_VERSION@|1.4.369|g" \
    vrooom_icd.json.in > vrooom_icd_release.json
```

Then point the factory at it:

```bash
export SF_VROOOM_ICD=/path/to/vrooom/vrooom_icd_release.json
python3 -m software_factory render vrooom doctor --probe
```

## Threads

The setting is driver-specific and the factory hardcodes none for VROOOM. At the commit above, the
driver's scheduler reads `VROOOM_THREADS` (seen in its source, not in its README):

```bash
export SF_VROOOM_THREADS_ENV=VROOOM_THREADS
python3 -m software_factory render vrooom bench --threads 4
```

Without `SF_VROOOM_THREADS_ENV` the receipt records `"control": "unverified"`. Lavapipe's
`LP_NUM_THREADS` is set automatically. A row whose thread count was controlled is never compared with
one whose count was not.

## Bench rules

Rows: `tier0_stdlib` (the current renderer, always run), then `clear_readback` and `scene_raster` for
each role. A row that could not run is listed as `not_run` with its reason, never dropped. With three
or more runs the first is reported on its own (`first_run_ms`, warm-up). A speed ratio is given only
between rows that did the same work at the same size and thread setting; otherwise it is `null` with
the reason.

To compare with Lavapipe or SwiftShader when they are installed:

```bash
SF_VK_ICD_DIRS=/folder/with/their/manifests \
  python3 -m software_factory render vrooom bench --roles vrooom,lavapipe,swiftshader
```

## Frame helper contract

`SF_VK_FRAME_CMD` is an argument list written as JSON, for example `["/opt/my-helper"]`. It is run in
the child environment with:

```
--scene FILE --width W --height H --out FILE.rgba --meta FILE.json
```

It must write `W * H * 4` bytes of RGBA8 to `--out` and `{"ms": <float>, "threads": <int or null>}` to
`--meta`, and exit 0. The scene file (`"schema": "sf-vk-scene/1"`) holds triangles, normals, base
colours, the camera and the key light of the scene `sf render bench` uses. When a frame comes back,
its difference from the Tier-0 frame is reported, not gated: the two shade differently. The gates are
that the frame is not empty and that runs hash the same.

## Receipt

`bench --out DIR` writes `vk-receipt.json` (schema `sf-vk/1`). It stores a hash of the manifest's
location, not the path, and `claims_certified` is always `false`. It is signed when `SF_RECEIPT_KEY`
is set.
