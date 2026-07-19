# Vendored OpenCV Models

Mimlork runs these models locally through OpenCV DNN. Camera frames are not uploaded.
The MediaPipe-converted model pipeline requires `opencv-python>=4.10`.

| File | Purpose | SHA-256 |
|---|---|---|
| `face_detection_yunet_2023mar.onnx` | YuNet face and five-landmark detection | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `facial_expression_recognition_mobilefacenet_2022july.onnx` | Seven-class facial-expression features | `4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9` |
| `person_detection_mediapipe_2023mar.onnx` | Primary-person region detection for pose estimation | `47fd5599d6fa17608f03e0eb0ae230baa6e597d7e8a2c8199fe00abea55a701f` |
| `pose_estimation_mediapipe_2023mar.onnx` | 33-point body pose, visibility, and presence | `9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f` |
| `palm_detection_mediapipe_2023feb.onnx` | Palm boxes and seven palm landmarks | `78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c` |
| `handpose_estimation_mediapipe_2023feb.onnx` | 21-point hand pose and confidence | `db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c` |

Sources:

- <https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet>
- <https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition>
- <https://github.com/opencv/opencv_zoo/tree/main/models/person_detection_mediapipe>
- <https://github.com/opencv/opencv_zoo/tree/main/models/pose_estimation_mediapipe>
- <https://github.com/opencv/opencv_zoo/tree/main/models/palm_detection_mediapipe>
- <https://github.com/opencv/opencv_zoo/tree/main/models/handpose_estimation_mediapipe>

YuNet is distributed under `LICENSE-YUNET-MIT.txt`. The expression model and OpenCV Zoo files are distributed under `LICENSE-APACHE-2.0.txt`.
