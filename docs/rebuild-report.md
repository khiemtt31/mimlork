# Single-Model Gesture Rebuild Report

## Repository Audit

Before this rebuild, `app/similarity` loaded six ONNX models: YuNet face detection, facial-expression recognition, MediaPipe person detection, body pose, palm detection, and hand pose. It created separate face, pose, hand, and fallback shape descriptors and combined them through context-dependent weighted formulas.

The reusable parts were the PySide6 split-panel shell, camera capture, mirrored preview, zoom/pan viewport, manifest safety checks, latest-frame replacement concept, local-only execution, and orderly worker shutdown.

The replaced parts were descriptor generation, landmark decoding, multi-model score fusion, in-memory-only index construction, UI confidence handling, old model tests, and outdated documentation.

## Implemented Migration

1. Added one local PPHumanSeg foreground model.
2. Added a fixed-size vector built from binary mask geometry.
3. Added normalized cosine matrix search and max aggregation by meme ID.
4. Added original/mirrored precomputation and a validated NPZ cache.
5. Added automatic stale detection using model and image content hashes.
6. Added rolling-vote temporal stabilization and threshold rejection.
7. Kept one inference worker and formalized its latest-frame gate.
8. Added camera start/stop, embedding rebuild, status, score/name, and top-K UI.
9. Added command-line embedding generation and offline sample validation.
10. Replaced old architecture tests with encoder, database, grouping, sorting, rejection, stability, corruption, empty-index, and queue-gate coverage.

## Removal Report

Deleted active modules:

- `app/similarity/embedder.py`
- `app/similarity/index.py`
- `app/similarity/landmarks.py`
- `app/similarity/matcher.py`
- `app/similarity/worker.py`

Deleted learned model files:

- `face_detection_yunet_2023mar.onnx`
- `facial_expression_recognition_mobilefacenet_2022july.onnx`
- `person_detection_mediapipe_2023mar.onnx`
- `pose_estimation_mediapipe_2023mar.onnx`
- `palm_detection_mediapipe_2023feb.onnx`
- `handpose_estimation_mediapipe_2023feb.onnx`

The YuNet-specific license was removed with YuNet. The Apache license remains for PPHumanSeg. Tracked bytecode and generated `egg-info` artifacts were also removed and are now ignored.

## Architecture Decision

The attached rebuild plan suggested CLIP/OpenCLIP/DINO as baseline whole-image encoders, while the latest user direction specifically requested foreground extraction and color-independent gesture comparison. This implementation follows that refinement with a single segmentation model plus deterministic geometry encoding.

The current embedding contract is `pphumanseg-gesture-detail-v1`: one PPHumanSeg mask locates the subject, then deterministic features compare whole-body silhouette geometry plus masked grayscale texture, interior edges, and interior gradient orientation. It still avoids adding a second embedding model, which would recreate model-combination complexity.

## Known Limitations

- The deterministic interior-detail features can help with clothing folds, facial contrast, and props inside the subject, but they are still not semantic face-expression recognition.
- Non-human references use a deterministic fallback, but live detection is human-only.
- Similar gestures may remain ambiguous when source images differ in ways not captured by masked luminance and edges.
- One combined mask does not separate multiple people.
- Text or props overlapping the foreground can alter its outline.
- Temporal stabilization trades immediate switches for a steadier display. A
  small-margin top result must persist for one full history window, but it is
  never blocked indefinitely by the previously displayed result.
- Thresholds require calibration against real camera recreations, not just self-matches.

## Recommended Measured Experiments

1. Capture several camera recreations per meme and record top-five scores and confusion pairs.
2. Add more references to ambiguous meme IDs before changing the architecture.
3. Test subject-mask-only background augmentation to verify background invariance and measure how masked interior detail changes scores.
4. Tune `min_similarity`, history size, and switch margin from observed score distributions.
5. If facial memes remain unusable, evaluate one contrastively fine-tuned silhouette/edge encoder. Keep production inference as one vector and cosine search; do not restore specialized model voting.
