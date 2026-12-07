from dataclasses import dataclass
from pathlib import Path
import threading
import time

import cv2 as cv
import mediapipe as mp

from yoyo_tracker.yoyo import ColorControls, YoyoTracker

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
PALM_INDICES = (0, 5, 9, 13, 17)  # Wrist and the four finger bases.
MAX_RESULT_AGE_MS = 250


@dataclass(frozen=True)
class Observation:
    timestamp_ms: int
    result: mp.tasks.vision.HandLandmarkerResult


class HandResults:
    """One bounded, timestamped snapshot shared with MediaPipe's callback."""

    def __init__(self):
        self._lock = threading.Lock()
        self._latest = None

    def on_result(self, result, output_image, timestamp_ms):
        with self._lock:
            if self._latest is None or timestamp_ms > self._latest.timestamp_ms:
                self._latest = Observation(timestamp_ms, result)

    def snapshot(self):
        with self._lock:
            return self._latest


def palm_positions(result):
    """Normalized image coordinates keyed by anatomical handedness, not list order.

    Input must be unmirrored. If labels collide, retain the more confident hand.
    These are image-plane estimates, not world coordinates or persistent IDs.
    """
    palms = {}
    scores = {}
    for landmarks, categories in zip(result.hand_landmarks, result.handedness):
        if not categories:
            continue
        category = max(categories, key=lambda item: item.score)
        label = category.category_name
        if label not in ("Left", "Right") or category.score <= scores.get(label, -1):
            continue
        scores[label] = category.score
        palms[label] = (
            sum(landmarks[i].x for i in PALM_INDICES) / len(PALM_INDICES),
            sum(landmarks[i].y for i in PALM_INDICES) / len(PALM_INDICES),
        )
    return palms


def draw_overlay(frame, observation, now_ms, fps, yoyo=None):
    age = None if observation is None else max(0, now_ms - observation.timestamp_ms)
    fresh = age is not None and age <= MAX_RESULT_AGE_MS
    palms = {}
    if fresh:
        result = observation.result
        for landmarks in result.hand_landmarks:
            mp.tasks.vision.drawing_utils.draw_landmarks(
                frame, landmarks, mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
            )
        palms = palm_positions(result)

    # Mirror only the display; inference and stored measurements stay unmirrored.
    frame = cv.flip(frame, 1)
    height, width = frame.shape[:2]
    for label, (x, y) in palms.items():
        point = (max(0, min(width - 1, width - 1 - int(x * width))),
                 max(0, min(height - 1, int(y * height))))
        cv.circle(frame, point, 8, (0, 255, 255), 2)
        cv.putText(frame, f"{label} palm", (point[0] + 10, point[1]),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    status = "waiting" if age is None else f"{age} ms" + (" STALE" if not fresh else "")
    lines = [f"Capture FPS: {fps:.1f} | Hand age: {status}",
             " | ".join(f"{label}: {'tracked' if label in palms else 'missing'}"
                        for label in ("Left", "Right"))]
    if yoyo is not None:
        lines.append("Yo-yo: " + ("tracked" if yoyo.center is not None else "missing"))
        if yoyo.center is not None:
            x, y = yoyo.center
            point = (width - 1 - round(x), round(y))
            cv.circle(frame, point, max(2, round(yoyo.radius)), (255, 0, 255), 2)
            cv.circle(frame, point, 3, (255, 0, 255), -1)
    for row, text in enumerate(lines):
        cv.putText(frame, text, (10, 25 + row * 25), cv.FONT_HERSHEY_SIMPLEX,
                   0.55, (0, 255, 0), 1)
    return frame


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Hand model missing: {MODEL_PATH}. Restore models/hand_landmarker.task.")
    results = HandResults()
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
        num_hands=2, result_callback=results.on_result,
    )
    camera = cv.VideoCapture(0)
    try:
        if not camera.isOpened():
            raise RuntimeError("Could not open camera 0")
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            tracker = YoyoTracker()
            controls = ColorControls()
            cv.namedWindow("YoYo Tracker", cv.WINDOW_AUTOSIZE)
            cv.setMouseCallback("YoYo Tracker", controls.on_mouse)
            start = time.perf_counter()
            fps_start, frame_count, fps = start, 0, 0.0
            last_timestamp = -1
            while True:
                success, frame = camera.read()
                if not success:
                    raise RuntimeError("Camera stopped returning frames")
                captured = time.perf_counter()
                timestamp = max(last_timestamp + 1, int((captured - start) * 1000))
                last_timestamp = timestamp
                frame_count += 1
                if captured - fps_start >= 1.0:
                    fps = frame_count / (captured - fps_start)
                    fps_start, frame_count = captured, 0
                rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
                landmarker.detect_async(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp)
                settings = controls.read()
                yoyo, mask = tracker.update(frame, timestamp, settings)
                controls.set_preview(frame)
                now_ms = int((time.perf_counter() - start) * 1000)
                display = draw_overlay(frame, results.snapshot(), now_ms, fps, yoyo)
                controls.draw_swatch(display, settings)
                cv.imshow("YoYo Tracker", display)
                cv.imshow(controls.window, cv.flip(mask, 1))
                key = cv.waitKey(1) & 0xFF
                if key == ord("r"):
                    tracker.reset()
                if key == ord("q"):
                    break
    finally:
        camera.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
