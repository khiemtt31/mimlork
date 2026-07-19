# Mimlork

Mimlork is a small macOS-first desktop app that compares the live default camera image against local meme image files and displays the best matching meme.

The app is local-only for normal use. It does not upload webcam frames, use a backend server, use a database server, or require a browser runtime.

## Install

Use Python 3.14.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Run

```bash
python -m app.main
```

The window title is `Mimlork`. The app requests the default camera at `2560x1440`, mirrors the preview, and exits with an error dialog if the camera cannot be used.

Startup and runtime diagnostics are printed in the same terminal. A healthy startup reports 15 loaded assets, 15 indexed embeddings, and the camera's actual capture resolution.

## Meme Files

Put static meme images here:

```text
memes/pin-memes/
```

Supported formats:

```text
.png
.jpg
.jpeg
.webp
```

Mimlork uses the 15 user-provided images in `memes/pin-memes`. Replace or extend them by adding files and listing them in `memes/pin-memes/manifest.json`:

```json
{
  "assets": [
    { "id": "dog-side-eye", "file": "dog-side-eye.jpg" },
    { "id": "timeout-gesture", "file": "timeout-gesture.jpg" }
  ]
}
```

Manifest entries must contain only `id` and `file`. There are no groups, gesture names, labels, or manual mappings in the MVP.

## Matching

At startup, Mimlork loads every valid manifest asset and builds a local gesture descriptor for each image. During runtime, it builds the same descriptor for the mirrored camera frame, compares it against all meme descriptors, and selects the highest-similarity image.

The descriptor combines four local evidence channels. YuNet and the facial-expression model describe faces; OpenCV Zoo's MP-Person plus MP-Pose models describe 33 body landmarks; MP-Palm plus MP-HandPose describe up to two 21-landmark hands; and a center-weighted gradient-shape descriptor remains the fallback for animals, animated characters, or low-confidence landmark detections. Body and hand coordinates are confidence filtered and normalized for position and scale while preserving gesture orientation. A centered-hand fallback also handles a palm so close that it is larger than the palm detector's normal range. Mirrored meme variants make left/right gestures equivalent.

Landmarks contribute only when both the live frame and a candidate meme contain the corresponding confident feature. When both body and hand evidence are available they carry 85% of the score; with body only, pose carries 65%; with hands only, hand shape carries 55%. This prevents a hallucinated or one-sided landmark from creating a false match while allowing gesture evidence to outweigh a similar facial expression.

Matching has no fixed sampling delay, vote history, or cooldown. Every camera frame is eligible; while inference is busy, intermediate frames are replaced by the newest available frame instead of being queued. The first result above `min_similarity` is displayed immediately. Later switches require the top two candidates to differ by at least `min_switch_margin`; ambiguous changes keep the current meme. This is confidence gating, not a time delay.

The camera panel has digital zoom controls from 100% to 400%. At zoom levels above 100%, click and drag the camera image to reposition it; the mouse wheel also changes zoom. The visible crop is the same crop sent to the matcher, so the controls can frame a face or gesture without physically moving closer to the camera. Click the percentage button to reset the full camera view.

## Runtime Flow

```mermaid
flowchart LR
    Files["Local meme files"] --> Store["Validate manifest"]
    Store --> Index["Build meme descriptors once"]
    Camera["Default camera"] --> Mirror["Mirror each frame"]
    Mirror --> Viewport["Apply zoom/pan viewport"]
    Viewport --> Preview["Right panel preview"]
    Viewport --> Sample["Keep latest frame"]
    Sample --> Describe["Face + body + hands + shape"]
    Describe --> Search["Weighted gesture similarity"]
    Index --> Search
    Search --> Display["Immediately update left panel"]
```

## MVP Phase Status

- Phase 1 complete: Python 3.14 project, validated JSON config, data models, and launchable dark split-screen shell.
- Phase 2 complete: mirrored default camera capture, 15 user-provided local assets, latest-frame descriptor matching without a fixed sampling delay, immediate display updates, and clean shutdown.
- Phase 3 complete: equal resizable panels, contain scaling, rounded dark containers, camera zoom/pan framing, visual-only placeholders, and camera failure dialog.
- Phase 4 smoke-checked: package imports, asset validation, 15/15 embedding build, self-match and mirrored-frame search, immediate result updates, offscreen UI structure, live camera capture, end-to-end meme selection, and worker shutdown.

The live camera smoke check on the development Mac negotiated `1552x1552` after the app requested `2560x1440`. Camera hardware is allowed to choose a supported fallback resolution.

## Config

Runtime settings live in `configs/runtime.json`:

```json
{
  "camera_index": 0,
  "requested_width": 2560,
  "requested_height": 1440,
  "detection_width": 640,
  "match_interval_ms": 0,
  "min_similarity": 0.50,
  "min_switch_margin": 0.06
}
```

`match_interval_ms: 0` disables fixed-interval throttling. Matching continuously processes the newest frame while allowing only one inference at a time, so slow frames cannot build a stale queue. `min_similarity: 0.50` rejects the weak 0.2–0.4 matches that the earlier shape-only gesture fallback allowed.

## Current Limitations

- Meme image ownership and licensing remain the responsibility of the supplied asset owner.
- Facial-expression classes are limited to angry, disgust, fearful, happy, neutral, sad, and surprised; concepts such as confusion are inferred from nearby visual expressions.
- Non-human and animated faces fall back partly or entirely to gradient-shape matching.
- Pose matching is designed for a primary person and up to two hands; crowded multi-person scenes are not classified independently.
- Static image similarity recognizes held gestures, not motion sequences such as waving.
- Some webcams may not support 2K capture even though the app requests it.
- Matching frames are downscaled for performance.
- Animated GIF support is not implemented.
- macOS is the first target.
- Packaging is intentionally deferred until the MVP behavior is verified.

## Recommended Next Steps

- Add a local cross-species semantic vision encoder when Python 3.14-compatible model support is practical.
- Collect labeled webcam recreations of each meme to calibrate per-pack thresholds and measure confusion, rather than relying only on image self-matching.
- Add optional animated GIF playback after static matching quality is satisfactory.
- Add meme-pack reload support so assets can change without restarting the app.
- Package and sign the macOS application after testing on multiple camera models.
