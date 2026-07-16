# Phase 4: Manual Test And Summarize

## Goal

Verify the MVP manually, fix critical breakages, and write a clear implementation summary.

## Phase Output

A manually verified MVP with documented behavior, limitations, and next steps.

## No Automated Tests For MVP

The user answered that tests are not needed for the MVP. Do not spend implementation time building pytest coverage unless explicitly requested later.

Use a strict manual smoke-test checklist instead.

## Manual Smoke Test Checklist

- [x] App starts with `python -m app.main`.
- [x] Window title is `Mimlork`.
- [x] App uses dark theme.
- [x] Window shows exactly two equal panels.
- [x] No labels are visible.
- [x] No buttons are visible.
- [x] No grouping names are visible.
- [x] Camera opens using the default camera.
- [x] Camera preview appears on the right.
- [x] Camera preview is mirrored.
- [x] Camera preview is clean with no landmarks.
- [x] Meme image appears on the left after assets are available.
- [x] Meme image fits fully inside the panel.
- [x] Meme is chosen by similarity against local meme images.
- [x] A new best match updates the selected meme immediately.
- [x] No vote history or cooldown delays the display update.
- [x] Low-similarity frames do not constantly erase the current meme.
- [x] Missing meme files do not crash the app.
- [x] Invalid manifest entry is ignored.
- [x] Unsupported image extension is ignored.
- [x] Camera failure shows an error and exits.
- [x] Closing the app releases the camera.
- [x] No webcam frames are uploaded.

## README Summary To Write

Update `README.md` with:

- What Mimlork does.
- How to install dependencies.
- How to run the app.
- Where meme image files go.
- How `manifest.json` works.
- How image similarity matching works at a high level.
- Current MVP limitations.
- Next recommended improvements.

## Known Limitations To Document

- Image similarity quality depends heavily on the embedding backend.
- A generic image embedder may not always match human intuition for memes.
- 2K camera capture may not be supported by every webcam.
- Matching may internally downscale frames for performance.
- GIF support is optional.
- macOS is the only first target.
- No packaging until MVP behavior is working.

## Checklist

- [x] Run the app from a clean terminal.
- [x] Complete the manual smoke-test checklist.
- [x] Fix critical app crashes.
- [x] Fix critical UI distortion.
- [x] Fix camera shutdown bugs.
- [x] Confirm no manual grouping system exists in config, manifest, or code.
- [x] Update README.
- [x] Summarize implemented files.
- [x] Summarize what works.
- [x] Summarize what is intentionally not included.
- [x] List next implementation options.

## Phase Done When

- Manual smoke testing passes well enough for MVP.
- README is accurate.
- The user can run the app and understand where to place meme images.
- Remaining limitations are explicit.
- The implementation does direct image-to-image matching, not manual grouping.
