# YoYo Tracker

A Python semester project for real-time yo-yo trick recognition. Currently implements webcam capture and asynchronous two-hand tracking; yo-yo detection and recognition are future milestones.

## Run

Requires Python 3.14+, uv, and a webcam accessible as camera 0.

```powershell
uv sync --locked
uv run yoyo-tracker
```

The tracked `models/hand_landmarker.task` file must be present. Run from a source checkout; standalone wheel model packaging is not implemented. Press `q` in the video window to exit.

## Hand tracking

MediaPipe receives unmirrored RGB frames. Only the display is mirrored, so Left/Right refer to the performer's anatomical hands. Palm coordinates average landmarks 0, 5, 9, 13, and 17 (wrist and finger bases), in normalized, unmirrored image coordinates. They are keyed by MediaPipe handedness rather than detection list order. Classification can still flicker or fail during occlusion; these labels are not persistent person IDs.

The overlay shows capture-loop FPS, age of the latest hand observation, and whether each palm is tracked. Results older than 250 ms are suppressed and marked stale. A fresh empty result immediately marks both hands missing. FPS includes processing/display overhead; result age measures time since frame capture, not camera hardware latency. Old hand landmarks may be drawn over a newer display frame; future feature extraction must match observations by timestamp.

The callback retains only one timestamped result under a lock. Camera and window cleanup runs even on errors. OpenCV contrib is the sole OpenCV distribution because MediaPipe requires it.

## Validation

```powershell
uv run python -m unittest discover -s tests -v
```

For a live check, show each hand separately, then both, cross their positions, hide them, and verify labels/missing indicators and result age. Check `q` exits cleanly. Actual accuracy and latency depend on the camera and lighting.

## Next milestones

1. Validate hand tracking on live footage (current implementation).
2. Add HSV color segmentation and contour-based yo-yo tracking with explicit missing detections.
3. Record timestamped video/observations and labeled trials.
4. Extract relative motion features and train a simple baseline.
5. Add temporal recognition, idle/unknown behavior, and session-separated evaluation.
