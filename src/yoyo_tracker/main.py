import cv2 as cv
import numpy as np
import mediapipe as mp
from pathlib import Path
import time
import threading

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "model.task"

drawing_utils = mp.tasks.vision.drawing_utils
hand_connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarkerResult = mp.tasks.vision.HandLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode

def draw_hand_landmarks(frame, result):
    for hand_landmarks in result.hand_landmarks:
        drawing_utils.draw_landmarks(
            frame,
            hand_landmarks,
            hand_connections,
        )

    return frame

latest_result = None
result_lock = threading.Lock()

def on_result(result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int): # type: ignore
    """callback for hand detect async"""
    global latest_result

    with result_lock:
        latest_result = result


def main() -> None:
    start_time = time.perf_counter()

    print(MODEL_PATH)

    # mediapipe setup
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=r"C:\Users\three\Documents\Projects\yoyo-tracker\models\hand_landmarker.task"),
        running_mode=VisionRunningMode.LIVE_STREAM,
        num_hands=2,
        result_callback=on_result)

    # opencv capture setup
    camera = cv.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("could not open camera")

    # camera.set(cv.CAP_PROP_FRAME_WIDTH,1920)
    # camera.set(cv.CAP_PROP_FRAME_HEIGHT,1080)
    
    # frame processing loop
    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            success, frame = camera.read()

            if not success:
                break

            frame = cv.flip(frame, 1)
            frame_timestamp_ms = int((time.perf_counter() - start_time) * 1000)   

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            landmarker.detect_async(mp_image, frame_timestamp_ms)

            if latest_result is not None:
                frame = draw_hand_landmarks(frame, latest_result)
            
            cv.imshow("YoYo Tracker", frame)

            if cv.waitKey(1) & 0xFF == ord("q"):
                break

    camera.release()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()