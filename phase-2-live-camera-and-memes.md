# Phase 2: Implement Live Camera And Meme Handling

## Goal

Connect the default webcam, display clean mirrored live video on the right, load local meme image files, compare the current camera frame against every meme image, and display the highest-similarity meme on the left.

This phase must implement direct image-to-image matching. Do not add manual grouping or gesture-name mappings.

## Phase Output

The app becomes usable. It shows the camera on the right and the best matching local meme image on the left.

## Files To Add Or Expand

```text
app/
├── camera/
│   ├── __init__.py
│   ├── worker.py
│   └── conversion.py
├── similarity/
│   ├── __init__.py
│   ├── embedder.py
│   ├── index.py
│   └── matcher.py
└── memes/
    ├── __init__.py
    └── store.py
```

## Camera Implementation

Implement in `app/camera/worker.py`.

```python
class CameraWorker(QObject):
    frame_ready = Signal(QImage)
    match_frame_ready = Signal(object)
    fatal_error = Signal(str)

    def __init__(self, config: RuntimeConfig) -> None
    def start(self) -> None
    def stop(self) -> None
    def _open_capture(self) -> cv2.VideoCapture
    def _read_loop(self) -> None
```

Camera rules:

- Use camera index `0` only.
- Request `2560x1440` capture.
- Mirror frames horizontally.
- Send the clean mirrored image to the UI.
- Create a downscaled copy for similarity matching using `detection_width` from config.
- If the camera cannot open, emit fatal error and exit the app.
- If frame reads fail repeatedly, emit fatal error and exit the app.
- Do not show landmarks or debug overlays.

Implement in `app/camera/conversion.py`.

```python
def cv_bgr_to_qimage(frame: np.ndarray) -> QImage
def resize_for_matching(frame: np.ndarray, width: int) -> np.ndarray
```

## Meme Store Implementation

Implement in `app/memes/store.py`.

```python
class MemeStore:
    def __init__(self, pack_dir: Path) -> None
    def load(self) -> list[MemeAsset]
    def all_assets(self) -> list[MemeAsset]
```

Manifest format:

```json
{
  "assets": [
    { "id": "dog-side-eye", "file": "dog-side-eye.jpg" },
    { "id": "timeout-gesture", "file": "timeout-gesture.jpg" }
  ]
}
```

Validation rules:

- Allow `.png`, `.jpg`, `.jpeg`, `.webp`.
- Allow `.gif` only if GIF support is implemented.
- Ignore missing files.
- Ignore files outside the meme pack directory.
- Ignore duplicate IDs.
- Do not require or accept grouping metadata.

## Similarity Implementation

The app should use a local image embedding backend.

Preferred MVP options:

- MediaPipe Image Embedder if setup is lightweight enough.
- OpenCLIP or another local image encoder if MediaPipe Image Embedder is not practical.
- A simple perceptual descriptor fallback only if model setup blocks progress.

The interface must hide the backend so it can be swapped later.

Implement in `app/similarity/embedder.py`.

```python
class ImageEmbedder:
    def __init__(self) -> None
    def embed_frame(self, frame: np.ndarray) -> np.ndarray
    def embed_image_file(self, image_path: Path) -> np.ndarray
    def close(self) -> None
```

Implement in `app/similarity/index.py`.

```python
class MemeEmbeddingIndex:
    def __init__(self, embedder: ImageEmbedder) -> None
    def build(self, assets: list[MemeAsset]) -> None
    def search(self, frame_vector: np.ndarray) -> MatchResult | None
```

Implement in `app/similarity/matcher.py`.

```python
def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float
def normalize_vector(vector: np.ndarray) -> np.ndarray
```

Matching rules:

- Build meme embeddings once at startup.
- Embed the current camera frame periodically, not necessarily every camera frame.
- Compare the current frame embedding against all meme embeddings.
- Return the single highest-similarity meme.
- If similarity is below `min_similarity`, keep the current displayed meme unless no meme is visible yet.
- Sample matching frames every `match_interval_ms` and display a new winner immediately.
- Do not classify into named groups.
- Do not display similarity scores in the UI.

## Immediate Update Behavior

The matching worker sends each completed result directly to `MainWindow`.

Update rules:

- Do not keep a winner history.
- Do not require repeated votes.
- Do not enforce a cooldown.
- Display a different qualifying winner as soon as matching completes.
- Keep the current meme for low-similarity results.

## Asset Sourcing Plan

The user does not have meme assets yet and requested internet sourcing.

Implementation must not blindly scrape copyrighted meme images. Use one of these safer approaches:

- Start with user-provided files if available later.
- Use openly licensed images from sources such as Wikimedia Commons or Openverse.
- Use project-created placeholder reaction-style images if licensing blocks progress.
- Keep only user-provided local files in `memes/pin-memes/`.
- The runtime manifest should contain only `id` and `file`.

Minimum useful pack:

- The current user-provided pack contains 9 images.
- Use visually different meme/reaction images so similarity testing is obvious.
- Prefer static `.png`, `.jpg`, or `.webp` first.
- GIF can wait until static images work.

## UI Integration

Extend `MainWindow`.

```python
class MainWindow(QMainWindow):
    def start_camera(self) -> None
    def on_frame_ready(self, image: QImage) -> None
    def on_match_frame_ready(self, frame: np.ndarray) -> None
    def on_fatal_camera_error(self, message: str) -> None
    def update_meme(self, result: MatchResult) -> None
```

Threading rules:

- Camera frame reading must not block the Qt UI thread.
- Embedding and similarity search should not block painting.
- If embedding is slow, run matching at a lower rate than camera preview.

## Checklist

- [x] Implement camera worker.
- [x] Request `2560x1440` from default camera.
- [x] Mirror the preview.
- [x] Convert OpenCV frames to QImage.
- [x] Show clean live camera on the right.
- [x] Downscale matching copy.
- [x] Load meme manifest.
- [x] Validate meme paths and formats.
- [x] Implement image embedding backend interface.
- [x] Build meme embedding index at startup.
- [x] Embed camera frames.
- [x] Compare frame embedding against every meme embedding.
- [x] Select highest-similarity meme.
- [x] Update immediately when the best asset ID changes.
- [x] Sample matching frames every 100 ms.
- [x] Show selected meme on the left.
- [x] Keep current meme for low-similarity frames.
- [x] Exit with an error if camera fails.
- [x] Release camera on app close.

## Phase Done When

- The right panel shows mirrored live camera.
- The left panel shows one local meme image.
- The displayed meme is selected by image similarity against local meme images.
- The app does not use manual grouping.
- The meme updates without an intentional history or cooldown delay.
- No labels, buttons, landmarks, or debug overlays are visible.
