# Mimlork Codebase Guide

This guide is for reading and understanding the Mimlork source code. Start here if
the folder structure, Qt threads, or image-matching pipeline are unfamiliar. The
[README](README.md) explains what the product does; this guide explains where the
behavior lives and how data moves through the Python code.

## 1. The One-Minute Mental Model

Mimlork is one local desktop application. It reads webcam frames, turns the visible
person into a gesture-detail vector, compares that vector with cached meme
vectors, and displays a stable result.

```mermaid
flowchart LR
    webcam[/Webcam frame/]
    viewport[Mirror and crop]
    encoder[Create gesture-detail vector]
    database[(Meme vectors)]
    search[Rank by cosine similarity]
    stabilizer[Choose stable result]
    screen[/Display meme/]

    webcam --> viewport --> encoder --> search
    database --> search
    search --> stabilizer --> screen
```

Four ideas explain most of the repository:

| Term | Plain meaning | Where to see it |
|---|---|---|
| Qt signal | A message sent from one object to another | `MainWindow` signal connections |
| Worker thread | A place for camera or model work that must not freeze the UI | `CameraWorker`, `InferenceWorker` |
| Subject mask | A black-and-white image where white means foreground person | `GestureEncoder.extract_subject_mask` |
| Embedding | A fixed list of 5,408 numbers describing subject geometry and interior detail | `encode_subject` |
| Stabilizer | Logic that stops a single noisy frame from immediately changing the displayed meme | `TemporalStabilizer` |

## 2. Repository Map

Read the tree by responsibility, not alphabetically:

```text
mimlork/
├── app/
│   ├── main.py                  program entry point
│   ├── config.py                reads and validates runtime.json
│   ├── models.py                shared data objects
│   ├── paths.py                 project-relative path helpers
│   ├── camera/
│   │   ├── worker.py            opens camera and emits frames
│   │   ├── viewport.py          zoom, pan, and crop calculations
│   │   └── conversion.py        OpenCV-to-Qt image conversion and resizing
│   ├── embeddings/
│   │   ├── encoder.py           PPHumanSeg mask and 5,408-value vector
│   │   ├── database.py          NPZ cache, cosine search, and ranking
│   │   └── similarity.py        score helper and temporal stabilizer
│   ├── memes/
│   │   ├── store.py             validates manifest entries
│   │   └── matcher.py           connects the encoder to database search
│   ├── workers/
│   │   └── inference.py         runs matching away from the UI thread
│   └── ui/
│       ├── main_window.py       application coordinator
│       ├── camera_panel.py      preview, zoom, and drag UI
│       └── meme_panel.py        selected meme display
├── configs/runtime.json         runtime settings
├── memes/pin-memes/             images and manifest.json
├── models/opencv/               PPHumanSeg ONNX model and license
├── data/embeddings/             generated meme_embeddings.npz cache
├── scripts/                     database build and sample validation commands
├── tests/                       behavior tests grouped by subsystem
├── README.md                    product and usage documentation
└── docs/rebuild-report.md       architecture change record and limitations
```

The small `__init__.py` files only mark Python packages. They contain no runtime
logic. The ONNX model and NPZ database are binary files; understand the Python code
that loads them instead of trying to read the binaries as text.

## 3. Recommended Reading Order

Do not begin with the 278-line encoder. Follow one path through the application:

| Order | File | Question to answer |
|---:|---|---|
| 1 | `app/main.py` | How does the program start? |
| 2 | `app/models.py` and `configs/runtime.json` | What data and settings are shared? |
| 3 | `app/ui/main_window.py` | Which objects are created and connected? |
| 4 | `app/camera/worker.py` | How does one webcam frame enter the app? |
| 5 | `app/workers/inference.py` | How does a frame become a UI update? |
| 6 | `app/memes/matcher.py` | Where are encoding and search joined? |
| 7 | `app/embeddings/database.py` | How are candidates scored and ranked? |
| 8 | `app/embeddings/similarity.py` | Why can raw top-1 differ from the displayed meme? |
| 9 | `app/embeddings/encoder.py` | How is the gesture-detail vector built? |
| 10 | matching files in `tests/` | What behavior must remain true? |

For a first pass, read only class names, method names, signal connections, and
return values. Read the NumPy and OpenCV calculations on a second pass.

## 4. Data You Will See Moving Through the Code

The pipeline changes one frame through these types:

```text
OpenCV camera frame
    np.ndarray, BGR color, height × width × 3

Subject mask
    np.ndarray, black/white, height × width

Gesture vector
    np.ndarray, float32, shape (5408,), L2 norm = 1

Raw matches
    tuple[MatchResult, ...], sorted best score first

Selected result
    MatchResult | None, chosen by TemporalStabilizer

UI update
    MatchUpdate, contains selected result, raw top matches, timings, and status
```

The shared dataclasses are in `app/models.py`:

- `RuntimeConfig` holds validated settings.
- `MemeAsset` describes one manifest image.
- `MatchResult` describes one ranked meme and its similarity.
- `MatchUpdate` is the complete message sent from inference to the UI.

## 5. Startup Flow

The console command `mimlork` points to `app.main:main` in `pyproject.toml`.

```mermaid
flowchart TD
    launch([Run Mimlork])
    main[Create QApplication]
    config[Load runtime.json]
    window[Construct MainWindow]
    manifest[Load meme manifest]
    model[Load PPHumanSeg]
    signature[Check embedding signature]
    valid{Cache valid?}
    cache[(Load NPZ cache)]
    rebuild[Rebuild meme vectors]
    inference[Start inference thread]
    show[Show window]
    camera[Start camera thread]

    launch --> main --> config --> window
    window --> manifest --> model --> signature --> valid
    valid -->|Yes| cache --> inference
    valid -->|No| rebuild --> inference
    inference --> show --> camera
```

Step by step:

1. `app/main.py` configures logging and creates `QApplication`.
2. `load_runtime_config` reads and validates `configs/runtime.json`.
3. `MainWindow.__init__` builds widgets and calls `_build_matching_pipeline`.
4. `MemeStore.load` validates `memes/pin-memes/manifest.json`.
5. `GestureEncoder` loads the ONNX model once.
6. `MemeEmbeddingDatabase.load_or_rebuild` loads a valid cache or regenerates it.
7. `MainWindow` creates one long-lived `InferenceWorker` and moves it to a
   `QThread`.
8. The window appears, then `QTimer.singleShot` starts the camera.

The model and embedding database are not created for every frame. They remain in
memory until the window closes.

## 6. One Live Frame from Camera to Screen

```mermaid
flowchart TD
    capture[/VideoCapture read/]
    mirror[Mirror frame]
    preview[Convert to QImage]
    cameraPanel[/Paint preview/]
    sample{500 ms elapsed?}
    crop[Apply viewport crop]
    resize[Resize for detection]
    gate{Inference busy?}
    newest[Replace pending frame]
    encode[Segment and encode]
    rank[Search top matches]
    stable[Stabilize selection]
    update[Build MatchUpdate]
    ui[/Update labels and meme/]

    capture --> mirror
    mirror --> preview --> cameraPanel
    mirror --> sample
    sample -->|No| capture
    sample -->|Yes| crop --> resize --> gate
    gate -->|Yes| newest
    gate -->|No| encode --> rank --> stable --> update --> ui
    newest -.->|After active job| encode
```

Important details:

- `CameraWorker` mirrors every frame before both preview and matching.
- The preview is emitted immediately; it does not wait for the model.
- Zoom and pan use the same `CameraViewport` for what the user sees and what the
  matcher receives.
- `match_interval_ms` controls how often a frame is sampled for inference.
- `LatestFrameGate` allows one active inference and at most one pending frame.
  When busy, a newer frame replaces the older pending frame.
- `InferenceWorker.process_frame` creates a `MatchUpdate` and emits `match_ready`.
- `MainWindow.on_match_ready` is back on the GUI thread and may safely update
  widgets.

## 7. Raw Top Matches Versus the Displayed Meme

This distinction explains many apparent UI bugs:

1. `MemeEmbeddingDatabase.search` returns raw top matches for the current frame.
2. `TemporalStabilizer.update` chooses which result is safe to display.
3. The debug label shows raw results, while the large meme panel shows the
   stabilized result.

Therefore, raw top-1 and the displayed meme can temporarily be different.

```mermaid
flowchart TD
    matches[/Raw ranked matches/]
    confident{Top score meets minimum?}
    empty{Full window empty?}
    same{No current result or same ID?}
    majority{Challenger has majority?}
    margin{Lead meets switch margin?}
    persistent{Same top ID for full window?}
    keepWeak[Keep current meme]
    keepVote[Keep current meme]
    keepMargin[Keep current meme]
    clear[Clear displayed result]
    switch[Display challenger]
    accept[Display latest result]

    matches --> confident
    confident -->|No| empty
    empty -->|No| keepWeak
    empty -->|Yes| clear
    confident -->|Yes| same
    same -->|Yes| accept
    same -->|No| majority
    majority -->|No| keepVote
    majority -->|Yes| margin
    margin -->|Yes| switch
    margin -->|No| persistent
    persistent -->|Yes| switch
    persistent -->|No| keepMargin
```

With the default configuration:

- a score below `0.55` is not confident;
- one different top result cannot switch the display;
- a challenger with enough votes and at least a `0.05` lead can switch;
- a smaller-margin challenger switches after it is top-1 for all five history
  entries, which is about 2.5 seconds at a 500 ms matching interval;
- five consecutive windows without a confident result clear the display.

Example: raw `Beluga Cat 0.854` can appear above `Thinking Baby 0.819` while
Thinking Baby remains displayed. The lead is `0.035`, below the `0.05` fast-switch
margin. If Beluga Cat stays top-1 for the complete five-entry history, it becomes
the displayed result instead of being blocked forever.

## 8. How Meme Images Become a Searchable Database

The manifest is the source of truth. An image in the folder but absent from the
manifest is not indexed.

```mermaid
flowchart TD
    manifest[/manifest.json/]
    validate[Validate IDs and paths]
    images[/Meme image files/]
    signature[Hash model and image sources]
    cache{NPZ signature matches?}
    load[(Load saved vectors)]
    variants[Create original and mirrored variants]
    mask[Segment reference foreground]
    fallback[Use reference-only fallback]
    vector[Build normalized vector]
    save[(Save vectors and metadata)]

    manifest --> validate
    images --> validate --> signature
    signature --> cache
    cache -->|Yes| load
    cache -->|No| variants --> mask
    mask -->|Person found| vector
    mask -->|No person| fallback --> vector
    vector --> save
```

`MemeStore` rejects malformed entries, unsupported file extensions, duplicate
file paths, missing files, and paths outside the meme directory. Multiple files
may intentionally share one meme ID.

`MemeEmbeddingDatabase.rebuild` creates original and mirrored vectors for each
valid file. The current eight images therefore create sixteen reference vectors.
During search, repeated IDs and mirrored variants are grouped by meme ID, and only
their highest score participates in final ranking.

`meme_embeddings.npz` stores:

- the normalized vector matrix;
- model name and vector dimension;
- source signature and creation time;
- meme ID, name, relative image path, and variant for every vector.

Changing the model, manifest details, or image contents changes the signature and
causes an automatic rebuild. Saving uses a temporary file followed by atomic
replacement, so a partial write does not replace a valid database.

## 9. How the Encoder Works

`app/embeddings/encoder.py` is the numeric core. Read it after understanding the
surrounding flow.

For a live frame, `GestureEncoder.extract_subject_mask`:

1. resizes the image to 192 × 192;
2. converts BGR to RGB;
3. scales and normalizes pixels for PPHumanSeg;
4. performs one OpenCV DNN forward pass;
5. chooses background or person for every pixel;
6. resizes and cleans the mask;
7. keeps the largest valid foreground component.

`encode_subject` normalizes the foreground and masked image crop into a square and
combines geometry with interior detail:

```text
60% geometry vector from silhouette occupancy, distance field, contour orientation, and projections
20% masked grayscale interior texture
12% masked interior edge occupancy
8% masked interior gradient orientation
```

These percentages are component energy weights, not separate model votes. The
final vector has 5,408 `float32` values and unit L2 length. Because vectors are
normalized, cosine similarity is one matrix-vector multiplication:

```python
scores = meme_vectors @ camera_vector
```

Raw RGB channels do not enter the saved or searched vector, but masked luminance
and edge detail do. `encode_mask` still exists as the 3,216-value geometry helper
used by tests and by the full subject encoder.

Stored references may use a GrabCut fallback when PPHumanSeg cannot find a human,
which keeps animals and cartoons searchable. Live camera frames never use that
fallback: they raise `NoSubjectError` so the room background cannot create a fake
match.

## 10. Threads and Signal Ownership

Mimlork uses three execution contexts:

| Context | Owns | Sends | Must not do |
|---|---|---|---|
| GUI thread | `MainWindow`, panels, labels, buttons | camera commands and inference requests | Run blocking camera/model loops |
| Camera thread | `CameraWorker`, `VideoCapture` | preview frames and sampled match frames | Modify widgets |
| Inference thread | encoder, database, matcher, stabilizer | `MatchUpdate` and rebuild completion | Modify widgets |

The most useful signal connections are in `MainWindow.start_camera` and
`MainWindow._build_matching_pipeline`:

```text
CameraWorker.frame_ready          -> MainWindow.on_frame_ready
CameraWorker.match_frame_ready    -> MainWindow.on_match_frame_ready
MainWindow.match_frame_requested  -> InferenceWorker.process_frame
InferenceWorker.match_ready       -> MainWindow.on_match_ready
MainWindow.rebuild_embeddings_requested -> InferenceWorker.rebuild_database
```

Only the GUI thread changes visible widgets. Workers communicate through signals.
On close, `MainWindow._stop_workers` stops both threads and closes the encoder.

## 11. Configuration

`configs/runtime.json` is parsed into `RuntimeConfig` by `app/config.py`.

| Setting | Current value | Effect |
|---|---:|---|
| `camera_index` | `0` | Default webcam |
| `requested_width` | `2560` | Requested capture width |
| `requested_height` | `1440` | Requested capture height |
| `detection_width` | `640` | Maximum sampled-frame width sent to inference |
| `match_interval_ms` | `500` | Time between matching samples |
| `min_similarity` | `0.55` | Lowest score treated as confident |
| `min_switch_margin` | `0.05` | Fast-switch lead over current result |
| `result_history_size` | `5` | Stabilizer history length |
| `top_k` | `5` | Number of raw results shown and returned |

Model, meme, and embedding paths must stay inside the project. When adding a new
setting, update `app/models.py`, `app/config.py`, `configs/runtime.json`, its
consumer, and relevant tests together.

## 12. Where to Make Common Changes

| Goal | Start here | Then verify |
|---|---|---|
| Add or remove memes | images and `manifest.json` | rebuild cache, meme-pack tests, documented counts/examples |
| Change matching thresholds | `runtime.json` | similarity tests and real camera score samples |
| Change result stabilization | `similarity.py` | raw-versus-selected behavior and `test_similarity.py` |
| Change vector geometry | `encoder.py` | dimension, database version, cache, tests, and docs |
| Replace segmentation model | model file and `encoder.py` | preprocessing, license, model name, cache signature, docs |
| Change zoom or crop | `viewport.py`, `camera_panel.py` | viewport and panel tests |
| Change sampling or capture | `camera/worker.py` | latest-frame gate and camera behavior |
| Change ranking or grouping | `database.py` | database and meme-pack tests |
| Change controls or labels | `main_window.py` and panel files | offscreen UI test |

## 13. Debugging by Symptom

| Symptom | Follow this path |
|---|---|
| Camera does not open | `CameraWorker._open_capture` → camera logs and permission |
| Preview works but no matches | `match_frame_ready` → `LatestFrameGate` → `InferenceWorker.process_frame` |
| Status says no person | `GestureEncoder.extract_subject_mask` → coverage checks |
| Top-1 differs from displayed meme | `TemporalStabilizer.update` → history, threshold, and margin |
| Wrong ordering or score | `MemeEmbeddingDatabase.search` → vector normalization and grouping |
| Meme missing from all results | `manifest.json` → `MemeStore.load` → database rebuild |
| Zoomed preview and matching disagree | `CameraViewport` and `CameraWorker._read_loop` |
| UI freezes | look for camera/model/file work running on the GUI thread |

Use the status label for selected-state behavior and the debug label for raw
top-K behavior. They intentionally answer different questions.

## 14. Tests as Executable Documentation

Tests are grouped by the subsystem they explain:

| Test file | Behavior it documents |
|---|---|
| `test_camera_viewport.py` | zoom bounds, crop math, and pan clamping |
| `test_camera_panel.py` | zoom controls and drag interaction |
| `test_inference_gate.py` | one active job and newest pending frame |
| `test_encoder.py` | vector shape, normalization, and color independence |
| `test_database.py` | cache validity, grouping, ranking, and corruption handling |
| `test_similarity.py` | threshold and temporal switching rules |
| `test_meme_pack.py` | manifest coverage and reference self-matching |
| `test_main_window.py` | basic controls and loaded database status |

Run the full checks from the repository root:

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m compileall -q app scripts tests
.venv/bin/python -m pip check
git diff --check
```

Useful focused commands:

```bash
.venv/bin/python -m unittest tests.test_similarity -v
.venv/bin/python -m unittest tests.test_database -v
.venv/bin/python -m scripts.build_meme_embeddings
.venv/bin/python -m scripts.validate_samples path/to/camera-sample.jpg
```

Self-matching proves that each stored reference can find itself, including its
mirrored form. It does not prove that a real human recreation will match the meme.
Camera behavior still requires testing with real frames and camera permission.

## 15. A Practical Way to Learn the Codebase

Use these three short reading exercises:

1. **Trace startup:** begin at `app/main.py:main`, step into `MainWindow.__init__`,
   and stop after `_build_matching_pipeline`.
2. **Trace one frame:** begin at `CameraWorker._read_loop`, follow
   `match_frame_ready`, and continue until `MainWindow.on_match_ready`.
3. **Trace one meme:** begin with one entry in `manifest.json`, follow it through
   `MemeStore`, `MemeEmbeddingDatabase.rebuild`, `search`, and `MemePanel.set_image`.

For each exercise, write down only four things: input type, return type, signal
emitted, and next function. This prevents implementation details from hiding the
main flow.

## 16. Invariants to Protect

- PPHumanSeg is the only learned model in active code and model assets.
- Color pixels never enter saved or searchable gesture vectors.
- Live frames require a detected human foreground.
- Every database vector is fixed-size, finite, and L2-normalized.
- Reference paths remain inside the project and are stored relatively.
- Multiple files may share an ID; one file cannot be listed twice.
- Camera frames are mirrored before preview and matching.
- Preview and matching use the same viewport.
- Only one inference job runs at a time, with at most one pending frame.
- Only the GUI thread changes widgets.
- Workers release the camera and stop when the window closes.
- Code, README, this guide, model inventory, and rebuild report stay synchronized.
