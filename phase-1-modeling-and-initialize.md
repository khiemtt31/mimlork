# Phase 1: Modeling And Code Initialize

## Goal

Create the project structure, app models, JSON configs, local meme-pack skeleton, and a launchable PySide6 dark split-screen shell.

This phase must not introduce manual meme grouping. A meme is just an image file.

## Phase Output

The app launches as `Mimlork` with one dark 50/50 window. The left panel is reserved for meme output and the right panel is reserved for camera preview.

No camera, similarity, or meme matching logic is required yet.

## Files To Create

```text
mimlork/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   ├── models.py
│   ├── paths.py
│   ├── ui/
│   │   ├── __init__.py
│   │   ├── main_window.py
│   │   ├── meme_panel.py
│   │   └── camera_panel.py
│   ├── camera/
│   │   └── __init__.py
│   ├── similarity/
│   │   └── __init__.py
│   └── memes/
│       └── __init__.py
├── configs/
│   └── runtime.json
├── memes/
│   └── pin-memes/
│       ├── manifest.json
│       └── *.jpg
├── pyproject.toml
├── README.md
├── questions.md
├── mimlork.md
├── phase-1-modeling-and-initialize.md
├── phase-2-live-camera-and-memes.md
├── phase-3-ui-ux.md
└── phase-4-test-and-summarize.md
```

## Data Models

Implement in `app/models.py`.

```python
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class RuntimeConfig:
    camera_index: int
    requested_width: int
    requested_height: int
    detection_width: int
    match_interval_ms: int
    min_similarity: float

@dataclass(frozen=True)
class MemeAsset:
    id: str
    file: Path

@dataclass(frozen=True)
class ImageEmbedding:
    asset_id: str
    vector: list[float]

@dataclass(frozen=True)
class MatchResult:
    asset_id: str
    file: Path
    similarity: float
```

## Config Files

Create `configs/runtime.json`.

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

Create `memes/pin-memes/manifest.json`.

```json
{
  "assets": []
}
```

Final manifest entries should look like this:

```json
{
  "assets": [
    { "id": "dog-side-eye", "file": "dog-side-eye.jpg" },
    { "id": "timeout-gesture", "file": "timeout-gesture.jpg" }
  ]
}
```

No grouping field is allowed in the MVP manifest.

## Functions And Classes

Implement these in Phase 1.

```python
# app/main.py
def main() -> int

# app/paths.py
def project_root() -> Path
def config_path(name: str) -> Path
def default_meme_pack_path() -> Path

# app/config.py
def load_runtime_config(path: Path) -> RuntimeConfig

# app/ui/main_window.py
class MainWindow(QMainWindow):
    def __init__(self, runtime_config: RuntimeConfig) -> None
    def closeEvent(self, event) -> None

# app/ui/meme_panel.py
class MemePanel(QWidget):
    def set_placeholder(self) -> None
    def set_image(self, image_path: Path) -> None

# app/ui/camera_panel.py
class CameraPanel(QWidget):
    def set_placeholder(self) -> None
    def set_frame(self, image: QImage) -> None
```

## Implementation Notes

Use PySide6 widgets, not QML, for the MVP.

The window title must be `Mimlork`.

Use a dark stylesheet in `MainWindow`.

Use a horizontal layout with exactly two panels and equal stretch.

Each panel should have padding, margins, and rounded dark containers.

Do not add visible labels, buttons, menus, or toolbars.

## Checklist

- [x] Create package structure.
- [x] Create `pyproject.toml` with PySide6, OpenCV, NumPy, and the selected local image embedding dependency.
- [x] Create runtime config JSON.
- [x] Create meme manifest JSON; populated with user-provided assets in Phase 2.
- [x] Add dataclasses in `app/models.py`.
- [x] Add config loading functions.
- [x] Add path helper functions.
- [x] Build `MainWindow` with dark theme.
- [x] Build `MemePanel` placeholder.
- [x] Build `CameraPanel` placeholder.
- [x] Wire `main()` to launch the app.
- [x] Confirm the app launches on macOS.

## Phase Done When

- `python -m app.main` opens `Mimlork`.
- The app shows two equal dark panels.
- There are no visible buttons or labels.
- Runtime JSON loads without errors.
- No manual grouping config exists.
