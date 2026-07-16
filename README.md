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

Startup and runtime diagnostics are printed in the same terminal. A healthy startup reports 9 loaded assets, 9 indexed embeddings, and the camera's actual capture resolution.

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

Mimlork uses the 9 user-provided images in `memes/pin-memes`. Replace or extend them by adding files and listing them in `memes/pin-memes/manifest.json`:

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

At startup, Mimlork loads every valid manifest asset and builds a local visual descriptor for each image. During runtime, it periodically builds the same kind of descriptor for the mirrored camera frame, compares it against all meme descriptors with cosine similarity, and selects the highest-similarity image.

The current MVP uses a lightweight OpenCV/NumPy perceptual descriptor made from color, brightness, thumbnail, and edge information. The interface is intentionally isolated in `app/similarity/embedder.py` so it can later be swapped for MediaPipe Image Embedder, OpenCLIP, or another local image encoder.

Matching runs every 100 ms. A new highest-similarity result is displayed immediately, without vote history or cooldown. This favors fast gesture response and may allow more visible switching between close matches.

## Runtime Flow

```mermaid
flowchart LR
    Files["Local meme files"] --> Store["Validate manifest"]
    Store --> Index["Build meme descriptors once"]
    Camera["Default camera"] --> Mirror["Mirror each frame"]
    Mirror --> Preview["Right panel preview"]
    Mirror --> Sample["Downscale every 100 ms"]
    Sample --> Describe["Build frame descriptor"]
    Describe --> Search["Cosine similarity search"]
    Index --> Search
    Search --> Display["Immediately update left panel"]
```

## MVP Phase Status

- Phase 1 complete: Python 3.14 project, validated JSON config, data models, and launchable dark split-screen shell.
- Phase 2 complete: mirrored default camera capture, 9 user-provided local assets, direct descriptor matching every 100 ms, immediate display updates, and clean shutdown.
- Phase 3 complete: equal resizable panels, contain scaling, rounded dark containers, visual-only placeholders, and camera failure dialog.
- Phase 4 smoke-checked: package imports, asset validation, 9/9 embedding build, self-match search, immediate result updates, offscreen UI structure, live camera capture, end-to-end meme selection, and worker shutdown.

The live camera smoke check on the development Mac negotiated `1552x1552` after the app requested `2560x1440`. Camera hardware is allowed to choose a supported fallback resolution.

## Config

Runtime settings live in `configs/runtime.json`:

```json
{
  "camera_index": 0,
  "requested_width": 2560,
  "requested_height": 1440,
  "detection_width": 640,
  "match_interval_ms": 100,
  "min_similarity": 0.20
}
```

## Current Limitations

- Meme image ownership and licensing remain the responsibility of the supplied asset owner.
- Similarity quality depends on the descriptor backend and may not always match human meme intuition.
- Some webcams may not support 2K capture even though the app requests it.
- Matching frames are downscaled for performance.
- Animated GIF support is not implemented.
- macOS is the first target.
- Packaging is intentionally deferred until the MVP behavior is verified.

## Recommended Next Steps

- Replace the perceptual descriptor with a stronger local embedding model while keeping the current `ImageEmbedder` interface.
- Add optional animated GIF playback after static matching quality is satisfactory.
- Add meme-pack reload support so assets can change without restarting the app.
- Package and sign the macOS application after testing on multiple camera models.
