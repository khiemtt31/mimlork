# Mimlork

Mimlork is a local macOS-first desktop app that matches a live webcam gesture to local meme images. Version 0.2 replaces the former face, expression, pose, palm, and hand model stack with one foreground model and one measurable similarity operation.

```text
image → PPHumanSeg subject crop → normalized gesture-detail vector → cosine similarity
```

Normal use is offline. Frames are not uploaded, and the app does not require a server, browser runtime, or external API.

## Install and Run

Use Python 3.14.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m app.main
```

The main window provides a mirrored camera preview, matched meme image, meme name, similarity score, start/stop controls, embedding rebuild control, status area, and top-five diagnostics. Camera matching begins automatically; the controls allow it to be stopped and restarted.

## How Matching Works

PPHumanSeg is the only pretrained model. It extracts the primary human foreground from each camera frame and human meme reference. Mimlork then builds a 5,408-value vector from whole-subject geometry plus masked interior detail:

- normalized 48×48 silhouette occupancy;
- signed foreground/background distance field;
- contour-orientation histograms;
- horizontal and vertical silhouette projections;
- masked grayscale interior texture;
- masked interior edge occupancy;
- masked interior gradient-orientation histograms.

Each component and the combined vector are L2-normalized. Meme references are compared with a camera vector by cosine similarity:

```python
score = float(meme_vectors @ camera_vector)
```

Raw RGB channels, background color, face classes, landmark coordinates, and model-voting weights are not present in the searchable vector. Interior detail is based on masked luminance and edges, so clothing folds, facial contrast, and props inside the detected subject can affect matching. The foreground model itself necessarily receives RGB input to produce its subject mask.

For animal, cartoon, or other non-human meme references, a deterministic reference-only GrabCut fallback creates a binary foreground mask. A live frame must contain a person segmented by PPHumanSeg; otherwise the status area reports `No person detected` and the matcher does not force a result.

## Embedding Database

Meme embeddings are precomputed at:

```text
data/embeddings/meme_embeddings.npz
```

The database stores the model name, vector dimension, creation time, source signature, reference metadata, and normalized vectors. It is rebuilt automatically when the model, manifest, image content, or database format changes. The UI's `Rebuild embeddings` button performs an explicit rebuild in the long-lived inference thread, so the preview remains responsive.

Build it from the command line with:

```bash
python -m scripts.build_meme_embeddings
```

Each source image produces original and mirrored vectors. References with the same meme ID are grouped and their maximum score is used. This supports multiple reference images without a classifier.

## Meme Pack

Images and the manifest live in `memes/pin-memes/`. Supported formats are PNG, JPEG, and WebP.

```json
{
  "assets": [
    { "id": "thinking-baby", "name": "Thinking Baby", "file": "thinking-baby.jpg" },
    { "id": "timeout-gesture", "file": "timeout-gesture.jpg" }
  ]
}
```

`name` is optional and defaults to a title-cased ID. To add multiple references for one meme, add multiple entries with the same `id` and different files. File paths must remain inside the pack directory.

## Runtime Behavior

Matching runs at a controlled 500 ms interval. The UI owns a latest-frame gate: one inference can run at a time, and repeated camera events replace one pending frame rather than creating threads or an unbounded queue.

Low-confidence results below `min_similarity` are rejected. A five-result rolling vote and `min_switch_margin` stabilize switches. A challenger with a smaller score lead still replaces the displayed meme after it remains top-ranked for the full history window, so a valid top result cannot be blocked indefinitely. The top five raw matches remain visible for measurement while the meme panel shows only the stabilized winner.

```mermaid
flowchart LR
    Files["Manifest meme references"] --> Build["Build original and mirrored gesture-detail vectors"]
    Build --> Cache["Validated NPZ database"]
    Camera["Mirrored camera frame"] --> Segment["One PPHumanSeg inference"]
    Segment --> Mask["Binary human mask"]
    Mask --> Vector["Gesture-detail vector"]
    Cache --> Search["Cosine similarity and max per meme ID"]
    Vector --> Search
    Search --> Stable["Threshold and temporal stabilization"]
    Stable --> UI["Matched meme, name, and score"]
```

## Configuration

All runtime settings are centralized in `configs/runtime.json`:

```json
{
  "camera_index": 0,
  "requested_width": 2560,
  "requested_height": 1440,
  "detection_width": 640,
  "match_interval_ms": 500,
  "min_similarity": 0.55,
  "min_switch_margin": 0.05,
  "result_history_size": 5,
  "top_k": 5,
  "model_file": "models/opencv/human_segmentation_pphumanseg_2023mar.onnx",
  "meme_directory": "memes/pin-memes",
  "embedding_file": "data/embeddings/meme_embeddings.npz"
}
```

## Offline Validation

Pass camera-like sample images to:

```bash
python -m scripts.validate_samples test_samples/sample_rock.jpg test_samples/sample_thinking.jpg
```

The command prints the best result, similarity, and configured top K. It reports unreadable images and samples without a segmented person without crashing.

Run the repository checks with:

```bash
.venv/bin/python -m unittest discover -v
.venv/bin/python -m compileall -q app scripts tests
.venv/bin/python -m pip check
git diff --check
```

## Known Limitations

- The vector now captures some internal contrast and edge detail, but it is still not a face-expression classifier and can miss subtle expressions such as an eyebrow raise.
- PPHumanSeg is human-specific. Animal/cartoon fallbacks are available for stored references, not live subject detection.
- Normalizing translation and scale improves pose comparison but removes some original composition information.
- Similar outlines can produce high scores; the default threshold is a starting point and should be calibrated with real webcam recreations.
- Static vectors cannot recognize motion sequences such as waving.
- Text overlays are ignored only when they remain outside the extracted foreground; text crossing a subject can affect the mask and interior detail.
- Crowded scenes are represented as one combined foreground mask.
- Matching frames are downscaled for performance, and camera hardware may negotiate a lower resolution than requested.

See `docs/rebuild-report.md` for the audit, migration/removal report, and recommended experiments. See `guideline.md` for the codebase reading guide.

## GitHub Automation

The `CI` workflow validates Python 3.14 on every push and pull request with Qt
configured for offscreen tests. The `Pages` workflow builds and deploys the
static project documentation and illustrative browser demo whenever `main`
changes.

Build the exact Pages artifact locally with:

```bash
python -m scripts.build_pages --output build/pages
```

Open `build/pages/index.html` directly in a browser. The generated site includes
only representative images listed by `memes/pin-memes/manifest.json`; the build
rejects paths outside that meme pack. The command can be rerun safely: it
replaces only an output directory marked as a prior Mimlork Pages build.

To publish, set the repository's Pages source to **GitHub Actions**. GitHub Pages
hosts only the static documentation and mock scenarios; the real webcam,
PPHumanSeg, OpenCV, and PySide6 runtime remains in the local desktop app.
