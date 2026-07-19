# Mimlork Codebase Reading Guide

This guide explains how Mimlork is structured, how data moves through the app, and which files to read when changing a feature. Read it alongside `README.md`: the README explains the product, while this file explains the implementation.

## 1. Start With the Mental Model

Mimlork is a local PySide6 desktop application with three main responsibilities:

1. Load and describe the configured meme images once during startup.
2. Continuously capture, mirror, crop, and describe live camera frames.
3. Compare each live descriptor with the meme index and display the strongest confident match.

`MainWindow` is the coordinator. It owns the UI panels, camera worker, matching worker, and the state used to prevent slow inference from building a stale frame queue.

```mermaid
flowchart TD
    Main["app/main.py<br/>Application entry point"] --> Window["app/ui/main_window.py<br/>Coordinator"]

    Window --> MemeUI["app/ui/meme_panel.py<br/>Matched image display"]
    Window --> CameraUI["app/ui/camera_panel.py<br/>Preview and controls"]

    Window --> CameraWorker["app/camera/worker.py<br/>Camera thread"]
    CameraUI --> Viewport["app/camera/viewport.py<br/>Zoom and pan state"]
    Viewport --> CameraWorker

    Window --> Store["app/memes/store.py<br/>Manifest validation"]
    Store --> Manifest["memes/pin-memes/manifest.json"]

    Window --> Index["app/similarity/index.py<br/>Descriptor index"]
    Index --> Embedder["app/similarity/embedder.py<br/>Image descriptor creation"]
    Embedder --> Landmarks["app/similarity/landmarks.py<br/>Body and hand models"]
    Index --> Matcher["app/similarity/matcher.py<br/>Similarity math"]

    Window --> MatchWorker["app/similarity/worker.py<br/>Matching thread"]
    MatchWorker --> Index
```

## 2. Recommended Reading Order

Read the code in this order. It follows the real application lifecycle and avoids jumping into low-level image math before understanding why it exists.

### Step 1: Configuration and shared data

- `app/models.py` contains the small immutable data objects shared between modules:
  - `RuntimeConfig`
  - `MemeAsset`
  - `MatchResult`
- `app/paths.py` resolves project-relative config, meme, and model paths.
- `app/config.py` loads and validates `configs/runtime.json`.

Important idea: configuration validation happens before the window starts. Invalid values raise `RuntimeError` instead of allowing partially valid runtime state.

### Step 2: Application startup

- `app/main.py` creates `QApplication`, loads runtime configuration, constructs `MainWindow`, and schedules camera startup.
- `app/ui/main_window.py` builds the UI and matching index in its constructor. The camera starts afterward through `QTimer.singleShot`.

```mermaid
sequenceDiagram
    participant Entry as app.main
    participant Config as app.config
    participant Window as MainWindow
    participant Store as MemeStore
    participant Index as MemeEmbeddingIndex
    participant MatchThread as Matching thread
    participant CameraThread as Camera thread

    Entry->>Config: load runtime.json
    Config-->>Entry: RuntimeConfig
    Entry->>Window: construct
    Window->>Store: load manifest assets
    Store-->>Window: validated MemeAsset list
    Window->>Index: build descriptors
    Window->>MatchThread: start MatchingWorker
    Entry->>Window: show window
    Entry->>Window: start_camera on next event-loop turn
    Window->>CameraThread: start CameraWorker
```

### Step 3: Meme pack loading

- `memes/pin-memes/manifest.json` is the source of truth for which images are searchable.
- `app/memes/store.py` validates every manifest entry and creates `MemeAsset` objects.
- Images that exist in the directory but are absent from the manifest are not indexed. The store logs a warning for them.

The manifest intentionally supports only `id` and `file`. Matching behavior is inferred from image content; there is no manual gesture-to-file mapping.

### Step 4: Descriptor generation and similarity

Read these files together:

- `app/similarity/embedder.py` turns an image into a `GestureDescriptor`.
- `app/similarity/landmarks.py` runs the person, pose, palm, and hand OpenCV DNN models and decodes their landmarks.
- `app/similarity/matcher.py` defines descriptor types and similarity formulas.
- `app/similarity/index.py` stores meme descriptors and searches them.

Each meme receives two descriptors at startup: its original image and a fully recomputed horizontally mirrored image. A camera frame receives one descriptor because the camera preview has already been mirrored.

```mermaid
flowchart LR
    Image["Meme or camera image"] --> Detect["Detect primary face with YuNet"]
    Image --> Person["MP-Person then 33-point MP-Pose"]
    Image --> Palm["MP-Palm then 21-point MP-HandPose"]
    Detect --> Subject["Crop around face or center subject"]
    Subject --> Shape["Shape descriptor<br/>orientation, edges, contrast"]
    Detect --> Face["Align face"]
    Face --> Expression["Expression model"]
    Face --> Geometry["Five-landmark geometry"]
    Person --> Pose["Confidence-filtered body geometry"]
    Palm --> Hands["Up to two hand geometries"]
    Shape --> Descriptor["GestureDescriptor"]
    Expression --> Descriptor
    Geometry --> Descriptor
    Pose --> Descriptor
    Hands --> Descriptor
```

Similarity is calculated as follows:

```text
face score = 0.85 * expression similarity + 0.15 * geometry similarity
visual score = 0.70 * face score + 0.30 * shape score

body + hands = 0.55 * pose + 0.30 * hands + 0.15 * visual
body only   = 0.65 * pose + 0.35 * visual
hands only  = 0.55 * hands + 0.45 * visual
```

Without a shared face, the visual score is the shape score. Pose or hand evidence is used only when both descriptors contain that feature with enough jointly visible points. Landmark comparison removes translation and scale, preserves orientation, downweights depth, and uses visibility/presence confidence. The centered-hand fallback is attempted only when normal palm detection produces no valid hand; it covers close palms such as `stop-hand` without causing animal images to enter hand scoring.

The index compares the camera descriptor with every original and mirrored meme variant, keeps the highest score per asset, and returns:

- the best asset;
- its similarity score;
- the margin between the best and second-best scores.

### Step 5: Live camera processing

- `app/camera/worker.py` owns `cv2.VideoCapture` and runs in the camera thread.
- `app/camera/conversion.py` converts BGR OpenCV arrays to Qt images and resizes matching frames.
- `app/camera/viewport.py` contains bounded zoom, pan, and crop calculations.

The preview and matching frame use the same normalized `CameraViewport`. Preview cropping happens in `CameraPanel`; matching cropping happens on the full-resolution OpenCV frame in `CameraWorker` before the frame is downscaled.

```mermaid
flowchart LR
    Capture["Camera capture"] --> Mirror["Mirror BGR frame"]

    Mirror --> QtImage["Convert to QImage"]
    QtImage --> PreviewCrop["CameraPanel applies viewport"]
    PreviewCrop --> Preview["Paint camera preview"]

    Mirror --> MatchCrop["CameraWorker applies viewport"]
    MatchCrop --> Resize["Downscale to detection width"]
    Resize --> Pending["MainWindow latest-frame gate"]
    Pending --> Describe["MatchingWorker builds descriptor"]
    Describe --> Search["Search meme index"]
    Search --> Confidence["MainWindow confidence gate"]
    Confidence --> MemePanel["Paint selected meme"]
```

### Step 6: UI and user interaction

- `app/ui/main_window.py` owns the two panels and worker lifecycle.
- `app/ui/camera_panel.py` paints the camera frame and handles zoom buttons, mouse wheel, and drag events.
- `app/ui/meme_panel.py` displays the matched image with contain scaling.

`CameraPanel` emits `viewport_changed` whenever zoom or position changes. `MainWindow` passes the immutable viewport value to `CameraWorker`. The worker protects its viewport state with a lock because the UI and camera loop operate on different threads.

## 3. Thread and Signal Model

There are three execution contexts:

| Context | Main responsibilities | Must not do |
| --- | --- | --- |
| GUI thread | Paint widgets, receive results, coordinate state | Run camera or model inference loops |
| Camera thread | Read, mirror, crop, and resize camera frames | Directly modify widgets |
| Matching thread | Build descriptors and search the meme index | Directly modify widgets |

```mermaid
sequenceDiagram
    participant UI as GUI thread
    participant Camera as Camera thread
    participant Match as Matching thread

    Camera->>UI: frame_ready QImage
    UI->>UI: CameraPanel.set_frame

    Camera->>UI: match_frame_ready ndarray
    alt No inference running
        UI->>Match: match_frame_requested
    else Inference already running
        UI->>UI: replace pending frame with newest frame
    end

    Match->>UI: match_ready MatchResult
    UI->>UI: apply threshold and margin gates
    UI->>UI: update MemePanel when accepted
    opt A pending frame exists
        UI->>Match: dispatch newest pending frame
    end
```

The `_match_in_flight` and `_pending_match_frame` fields in `MainWindow` are important. They guarantee that model inference processes at most one active frame plus one newest pending frame. Removing this gate can cause old camera frames to queue up and make the UI react several seconds late.

## 4. Confidence Gating

`MainWindow.on_match_ready` applies two different checks:

1. `min_similarity` rejects a weak best match. The default is `0.50`; the earlier `0.20` setting admitted visibly poor body matches from the shape fallback.
2. `min_switch_margin` prevents switching away from the current meme when the top candidates are too close.

The first accepted result is allowed immediately. After a meme is displayed, a new winner must have enough separation from the runner-up. This is why debugging a match requires looking at both `similarity` and `margin` in the terminal log.

## 5. Important Invariants

Preserve these rules when changing the code:

- Only manifest-listed images participate in matching.
- Asset IDs must be unique and file paths must remain inside the meme pack directory.
- Camera frames are mirrored before both preview and matching.
- Preview and matching must use the same zoom and pan viewport.
- Crop before downscaling so zoomed matching retains camera detail.
- UI widgets are updated only from the GUI thread.
- Intermediate matching frames are replaced, never accumulated.
- Original and mirrored meme descriptors must recompute face, pose, hand, and shape data independently.
- Worker shutdown must release the camera, stop both threads, and close model objects.

## 6. Where to Make Common Changes

| Goal | Primary files | Also check |
| --- | --- | --- |
| Add or rename a meme | `memes/pin-memes/manifest.json`, image file | `tests/test_meme_pack.py` |
| Change camera resolution | `configs/runtime.json` | `app/config.py`, `app/models.py` |
| Change zoom range or step | `app/camera/viewport.py` | `app/ui/camera_panel.py`, viewport tests |
| Change drag or wheel behavior | `app/ui/camera_panel.py` | `tests/test_camera_panel.py` |
| Change frame sampling | `app/camera/worker.py` | latest-frame gate in `MainWindow` |
| Change landmark extraction | `app/similarity/landmarks.py` | `embedder.py`, gesture and meme-pack tests |
| Change descriptor features | `app/similarity/embedder.py` | `landmarks.py`, `matcher.py`, gesture and meme-pack tests |
| Change score weights | `app/similarity/matcher.py` | runtime matching behavior |
| Change switching sensitivity | `configs/runtime.json` | `MainWindow.on_match_ready` |
| Change panel layout or styling | `app/ui/main_window.py`, panel modules | offscreen UI tests |
| Add a new config field | `app/models.py`, `app/config.py`, runtime JSON | every `RuntimeConfig` constructor |

## 7. How to Trace a Bug

### A meme is never selected

1. Confirm the file appears in `manifest.json`.
2. Look for `Loaded ... meme assets` and `Built similarity index ...` logs.
3. Run `tests/test_meme_pack.py` to verify manifest coverage and mirrored self-matching.
4. Inspect the logged similarity and margin from `MainWindow`.
5. Check face and landmark detection in `ImageEmbedder` and `MediaPipeLandmarkDetector`.

### The preview zooms but matching does not change

1. Confirm `CameraPanel._set_viewport` emits `viewport_changed`.
2. Confirm `MainWindow.on_camera_viewport_changed` updates `CameraWorker`.
3. Confirm `CameraWorker._read_loop` crops with the current viewport before resizing.

### The displayed result is delayed

1. Inspect `_match_in_flight` and `_pending_match_frame` in `MainWindow`.
2. Confirm only the newest pending frame is retained.
3. Check inference duration before increasing camera sampling frequency.

### The app hangs during exit

1. Follow `MainWindow._stop_workers`.
2. Confirm `CameraWorker.stop` sets its event.
3. Confirm the capture loop exits and releases `VideoCapture`.
4. Confirm both `QThread.wait` calls finish.

## 8. Tests and Validation

Run the automated suite from the repository root:

```bash
.venv/bin/python -m unittest discover -v
```

Useful supporting checks:

```bash
.venv/bin/python -m compileall -q app tests
.venv/bin/python -m pip check
git diff --check
```

The test modules have distinct purposes:

- `tests/test_camera_viewport.py` checks zoom bounds, crop geometry, and pan clamping.
- `tests/test_camera_panel.py` checks zoom controls and real mouse-drag interaction.
- `tests/test_meme_pack.py` checks that every supported image is indexed and self-matches when mirrored.

Automated self-matching confirms that the pipeline can recognize its indexed inputs. It does not guarantee that every human recreation of a meme pose will score correctly. Real camera testing is still necessary when descriptor features or score weights change.

## 9. A Short End-to-End Trace

When reading unfamiliar code, follow one frame:

1. `CameraWorker._read_loop` reads and mirrors it.
2. `CameraPanel.set_frame` receives a Qt copy for preview painting.
3. `CameraWorker` crops the OpenCV frame with `CameraViewport` and downsizes it.
4. `MainWindow.on_match_frame_ready` either dispatches it or saves it as the newest pending frame.
5. `MatchingWorker.process_frame` calls `MemeEmbeddingIndex.search_frame`.
6. `ImageEmbedder.embed_frame` builds face, body, hand, and shape descriptors.
7. `MemeEmbeddingIndex.search` scores all original and mirrored asset variants.
8. `MainWindow.on_match_ready` applies similarity and switch-margin gates.
9. `MemePanel.set_image` displays the accepted result.

If you understand those nine steps, you understand the central runtime path of Mimlork.
