# StaxPose

Real-time 3D pose estimation that runs fully on the phone. A live camera feed goes in, and full-body, hand and foot motion comes out, ready to drive a character rig.

## How it works

Six models run in a closed loop on every frame:

| Model | Job |
|---|---|
| YOLO26n | Finds the person (runs every 30 frames) |
| Body pose (RepViT) | 25 body keypoints with confidence |
| Body transformer | Refines body motion over time; outputs joint rotations, root motion and where the hands and feet will be next frame |
| Extremity pose (RepViT) | Hand and foot keypoints from crops placed by the body transformer |
| Hand transformer | Refines hand motion; 15 joint rotations per hand |
| Foot transformer | Refines foot motion; 3 joint rotations per foot |

The loop is what keeps it stable. The body transformer predicts where the hands and feet will be on the next frame, and the hand and foot models send a summary back into the body transformer. Each pose model also takes the previous frame's result as input, so motion stays smooth without a separate filter.

## Speed (full pipeline, on device, fp16)

| Device | Time per frame | FPS |
|---|---|---|
| iPhone 17 Pro Max (A19 Pro, Neural Engine) | 10.83 ms | 92.4 |
| Galaxy S24 (Snapdragon 8 Gen 3, Hexagon NPU) | 26.44 ms | 37.8 |

| Stage | iPhone 17 Pro Max | Galaxy S24 |
|---|---|---|
| Body pose | 1.30 ms | 2.54 ms |
| Body transformer | 2.77 ms | 5.57 ms |
| Extremity pose (4 crops) | 1.76 ms | 7.13 ms |
| Hand transformer (2 hands) | 2.62 ms | 9.95 ms |
| Foot transformer (2 feet) | 0.68 ms | 1.25 ms |

## Repo layout

| Folder | Contents |
|---|---|
| `models/` | PyTorch model code: pose networks, transformers, preprocessing, rotation math |
| `export/` | Export to Core ML (iOS), ExecuTorch + QNN (Android), ONNX and LiteRT, with parity tests |

## Export and parity tests

Each exported model is checked against the original PyTorch model on the same inputs, so the phone versions give the same answers as the training code.

```
pip install torch numpy pytest
pytest export
```
