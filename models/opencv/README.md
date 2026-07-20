# Vendored OpenCV Model

Mimlork uses one learned model, locally through OpenCV DNN. Camera frames are not uploaded.

| File | Purpose | SHA-256 |
|---|---|---|
| `human_segmentation_pphumanseg_2023mar.onnx` | PPHumanSeg binary human-foreground extraction | `552d8a984054e59b5d773d24b9b12022b22046ceb2bbc4c9aaeaceb36a9ddf24` |

Source: [OpenCV Zoo PPHumanSeg](https://github.com/opencv/opencv_zoo/tree/main/models/human_segmentation_pphumanseg).

The model and accompanying OpenCV Zoo files use Apache License 2.0; see `LICENSE-APACHE-2.0.txt`.

The segmentation model sees RGB pixels because that is its required input. Its output is reduced to a binary foreground mask. Only geometry derived from that mask enters Mimlork's saved vectors and cosine-similarity search.
