# Mimlork MVP Plan

## Goal

Build Mimlork as a small macOS-first desktop application that compares the live camera image against local meme images and displays the best matching meme.

The app has one clean visual screen:

| Left half | Right half |
|---|---|
| Best matching meme image | Mirrored live camera preview |

Normal use must stay local. The app should not upload webcam frames, require a backend server, use a database server, or require a browser runtime.

## Correct Product Direction

Mimlork is not a manual-grouping app.

There should be no hand-written meme groups in the MVP plan.

The app should treat memes as plain image assets. The live camera frame is compared directly against those meme images through a visual similarity model or descriptor. The highest-scoring meme image is shown on the left.

## MVP Matching Behavior

1. Load local meme image files.
2. Build a visual descriptor or embedding for each meme image.
3. Read the live camera frame.
4. Build a visual descriptor or embedding for the current camera frame.
5. Compare the camera descriptor against every meme descriptor.
6. Pick the single highest-similarity meme.
7. Display a new highest-similarity meme immediately after each matching sample.

The MVP is allowed to use a local image embedding model, such as MediaPipe Image Embedder or another lightweight local image encoder. It should compare images directly.

## Confirmed MVP Decisions

- Desktop only.
- macOS first.
- App name: `Mimlork`.
- Dark theme.
- One 50/50 split-screen window.
- Left panel shows the best matching meme image.
- Right panel shows clean mirrored camera video.
- No visible buttons.
- No visible text labels.
- No landmark/debug overlay.
- Default camera only.
- Request 2K camera capture, preferably `2560x1440`.
- Use JSON configs.
- Use local meme files.
- Static images first: `png`, `jpg`, `jpeg`, `webp`.
- GIF support is optional.
- No automated tests required for the MVP.
- Skip packaging until the MVP works.

## Runtime Flow

```mermaid
flowchart LR
    Memes[Local Meme Images] --> MemeEmbeddings[Precomputed Meme Embeddings]
    Camera[Default Webcam] --> Capture[2K Frame Capture]
    Capture --> Mirror[Mirror Frame]
    Mirror --> Preview[Right Panel: Clean Live Camera]
    Mirror --> FrameEmbedding[Current Frame Embedding]
    FrameEmbedding --> Similarity[Similarity Search]
    MemeEmbeddings --> Similarity
    Similarity --> Meme[Left Panel: Immediate Best Match]
```

## Required Stack

| Area | Technology |
|---|---|
| Language | Python 3.14 |
| Desktop UI | PySide6 |
| Camera | OpenCV |
| Image processing | NumPy |
| Similarity model | Local image embedding backend |
| Config | JSON |

## Four Phase Files

Detailed implementation planning is split into four files:

- `phase-1-modeling-and-initialize.md`
- `phase-2-live-camera-and-memes.md`
- `phase-3-ui-ux.md`
- `phase-4-test-and-summarize.md`

## Definition Of Done

The MVP is complete when:

- `Mimlork` launches as a dark split-screen desktop app.
- The right half shows mirrored live camera video.
- The left half shows the highest-similarity meme image.
- The app compares the camera frame against meme images directly.
- The displayed meme changes immediately when the highest-similarity result changes.
- The UI has no visible labels, buttons, or debug overlays.
- The app exits with an error if the camera cannot be used.
- The camera releases cleanly when the app closes.
- Webcam frames stay local.

## Do Not Build In MVP

- Manual meme grouping.
- Gesture-name mappings.
- User accounts.
- Cloud inference.
- Cloud webcam upload.
- Backend server.
- Database.
- Browser runtime.
- Packaging before the MVP works.
