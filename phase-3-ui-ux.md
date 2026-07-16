# Phase 3: Improve UI UX

## Goal

Make the single-screen app look intentional, clean, dark, resizable, and visually focused.

This phase must preserve the core product: left panel shows the best matching meme image, right panel shows mirrored live camera.

## Phase Output

The app feels like a polished visual display rather than a debug tool.

## UI Design Rules

The window must be clean and visual-only.

No visible text labels.

No visible buttons.

No menu bar.

No debug overlays.

No landmark drawings.

No grouping names.

Both panels should remain 50/50 after resizing.

Both images should fit fully inside their panels without ugly cropping.

The meme should always use contain scaling.

The camera should preserve aspect ratio and can letterbox if needed.

## Functions And Classes To Improve

```python
# app/ui/meme_panel.py
class MemePanel(QWidget):
    def resizeEvent(self, event) -> None
    def set_image(self, image_path: Path) -> None
    def _render_scaled_pixmap(self) -> None

# app/ui/camera_panel.py
class CameraPanel(QWidget):
    def resizeEvent(self, event) -> None
    def set_frame(self, image: QImage) -> None
    def _render_scaled_frame(self) -> None

# app/ui/main_window.py
def build_dark_stylesheet() -> str
def center_window(window: QMainWindow) -> None
```

## Visual Design

Use this layout direction:

```text
+--------------------------------------------------------------+
|                                                              |
|  +--------------------------+  +--------------------------+  |
|  |                          |  |                          |  |
|  |       meme image         |  |       live camera        |  |
|  |                          |  |                          |  |
|  +--------------------------+  +--------------------------+  |
|                                                              |
+--------------------------------------------------------------+
```

Suggested style values:

```text
window background: #09090b
panel background: #141418
panel border: #24242b
panel radius: 24px
outer padding: 24px
panel gap: 20px
```

## Placeholder Behavior

Before the first meme is selected, use a visual-only placeholder.

Do not show text instructions.

Acceptable placeholders:

- A subtle dark gradient.
- A centered abstract shape.
- A dim empty frame.

## Optional GIF Support

Animated GIF support is optional. Implement only after static images work.

If implemented:

```python
class MemePanel(QWidget):
    def set_movie(self, image_path: Path) -> None
    def clear_movie(self) -> None
```

GIF rules:

- Use `QMovie`.
- Scale GIF to fit the panel if possible.
- If scaling animated GIFs is awkward, show the first frame and leave full animation for later.

## Error Experience

Even though the app is visual-only, camera failure needs to be visible before exit.

Implement:

- Show a modal error dialog if camera cannot open.
- Exit after the user dismisses the error.
- Do not continue in a broken camera state.

## Checklist

- [x] Apply final dark theme.
- [x] Add panel padding, gap, rounded corners, and subtle borders.
- [x] Keep split exactly 50/50.
- [x] Preserve meme aspect ratio.
- [x] Preserve camera aspect ratio.
- [x] Remove all visible debug text.
- [x] Remove all visible controls.
- [x] Ensure no grouping names appear anywhere.
- [x] Ensure resizing does not distort images.
- [x] Add visual-only startup placeholder.
- [x] Add graceful camera error dialog before exit.
- [x] Explicitly defer optional animated GIF support; static formats are verified.

## Phase Done When

- The UI looks clean in dark mode.
- The app is understandable as a visual two-panel experience.
- Resizing works.
- Static memes display cleanly.
- No grouping wording appears in the UI.
- Optional GIFs either work or are deferred explicitly.
