# Mimlork Implementation Decisions

These decisions are the current build context after the latest clarification.

## Product

1. App type: desktop only.
2. First target OS: macOS.
3. App name/window title: `Mimlork`.
4. Core behavior: compare the live camera image against local meme images and show the best matching image.
5. Meme handling: a meme is just an image file, not a manually grouped item.

## Camera

1. Use the default camera only.
2. Request 2K capture, preferably `2560x1440`.
3. Mirror the preview like a selfie camera.
4. Show clean video only.
5. No landmarks or debug overlay.
6. Exit with an error if the camera cannot be used.

## Memes

1. Supported static formats: `png`, `jpg`, `jpeg`, `webp`.
2. Animated GIF support is optional.
3. Meme files and their manifest live under `memes/pin-memes/`.
4. Manifest entries should contain only `id` and `file`.
5. The app should pick the highest-similarity image.
6. The app should display each new best match immediately without vote history or cooldown.

## UI

1. Use a dark theme.
2. Use one 50/50 split-screen window.
3. Left side shows the selected meme image.
4. Right side shows the mirrored live camera.
5. No visible buttons.
6. No visible labels.
7. The meme image should always fit fully inside the left panel.
8. The app should be resizable.

## Project

1. Use JSON configs.
2. Use cleaner file separation.
3. No automated tests are required for the MVP.
4. Skip packaging until the MVP works.
