# YoYo Tracker

A Python semester project for real-time yo-yo trick recognition. Currently implements webcam capture asynchronous two-hand tracking, and HSV color-based yo-yo tracking. Trick recognition is a future milestone.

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

## Yo-yo tracking

A full-frame HSV mask and 3x3 morphological opening/closing remove small specks and fill small gaps. Contours outside the selected area range are discarded. Initial acquisition chooses the largest eligible contour; subsequent frames prefer the nearest candidate within a time-dependent distance gate. After 250 ms without a match, full-frame acquisition resumes. No ROI or motion prediction is used yet.

The magenta circle marks the current yo-yo detection. A missed detection returns `center=None` immediately, with no old position drawn. Observations carry the capture timestamp and unmirrored pixel coordinates; hand positions remain normalized and asynchronous, so they must be aligned and converted before future feature extraction. The contour area is a geometric measurement, not a confidence probability.

Left-click the yo-yo in the main video window to pick its color. The picker samples a small clean patch beneath the cursor (ignoring drawn overlays), sets a hue range of ?10 with wraparound, and lowers saturation/brightness thresholds by 60 from the sample. Area limits stay unchanged. Aim at a solid colored part, avoiding glare or the background; the sliders remain available for fine-tuning. The bottom-left swatch shows the midpoint of the current hue range at full saturation/brightness, so it also updates when you move the sliders. It represents the target hue, not every accepted shade.

Use the **Yo-yo color mask** window to tune tracking:

- Defaults target blue. Set H low/high for your yo-yo (OpenCV hue: 0?179). H low greater than H high selects across the hue boundary, e.g. 170?10 for red.
- Adjust S min and V min to reject dull or dark background pixels. White mask pixels are accepted colors.
- Adjust Area min/max in pixels squared for the apparent yo-yo size. Min greater than max rejects all contours.
- Press `r` to forget the current target and reacquire; `q` exits. Changing any slider also resets acquisition. Settings are currently session-only.

Use a distinctive color, contrasting background, and steady lighting. Same-color objects can cause false detections, and motion blur or occlusion can cause loss. Size filtering deliberately avoids strict circularity checks because a tilted or moving yo-yo may not appear circular. These defaults and the distance gate need validation with actual trick footage.

## Validation

```powershell
uv run python -m unittest discover -s tests -v
```

For a live check, show each hand separately, then both, cross their positions, hide them, and verify labels/missing indicators and result age. Check `q` exits cleanly. Actual accuracy and latency depend on the camera and lighting.

## Next milestones

1. Validate hand tracking on live footage (current implementation).
2. Validate HSV yo-yo tracking on live footage (implemented).
3. Record timestamped video/observations and labeled trials.
4. Extract relative motion features and train a simple baseline.
5. Add temporal recognition, idle/unknown behavior, and session-separated evaluation.

For a yo-yo check, tune the mask while holding the yo-yo still, move it across the frame, cover it to confirm the missing indicator, and reveal it elsewhere to check reacquisition. Try a same-color distractor and fast movement. Check both windows mirror consistently and hand overlays still work.
