import unittest
import cv2 as cv
import numpy as np
from yoyo_tracker.yoyo import ColorSettings, YoyoTracker


def frame(*blobs):
    image = np.zeros((240, 320, 3), np.uint8)
    for x, y, radius, color in blobs:
        cv.circle(image, (x, y), radius, color, -1)
    return image


BLUE = (255, 0, 0)


class YoyoTests(unittest.TestCase):
    def test_color_centroid_and_timestamp(self):
        observation, mask = YoyoTracker().update(frame((80, 100, 12, BLUE), (200, 100, 20, (0, 255, 0))), 123, ColorSettings())
        self.assertEqual(observation.timestamp_ms, 123)
        self.assertAlmostEqual(observation.center[0], 80, delta=1)
        self.assertAlmostEqual(observation.center[1], 100, delta=1)
        self.assertEqual(mask[100, 200], 0)

    def test_nearby_target_beats_larger_distractor(self):
        tracker = YoyoTracker()
        tracker.update(frame((60, 100, 10, BLUE)), 0, ColorSettings())
        observation, _ = tracker.update(frame((70, 100, 10, BLUE), (240, 100, 20, BLUE)), 33, ColorSettings())
        self.assertAlmostEqual(observation.center[0], 70, delta=1)

    def test_loss_and_reacquisition(self):
        tracker = YoyoTracker()
        tracker.update(frame((40, 100, 10, BLUE)), 0, ColorSettings())
        missing, _ = tracker.update(frame(), 33, ColorSettings())
        self.assertIsNone(missing.center)
        distant = frame((280, 100, 10, BLUE))
        gated, _ = tracker.update(distant, 66, ColorSettings())
        self.assertIsNone(gated.center)
        reacquired, _ = tracker.update(distant, 300, ColorSettings())
        self.assertAlmostEqual(reacquired.center[0], 280, delta=1)

    def test_wrapped_red_hue(self):
        for hue in (0, 179):
            hsv = np.uint8([[[hue, 255, 255]]])
            color = tuple(int(x) for x in cv.cvtColor(hsv, cv.COLOR_HSV2BGR)[0, 0])
            observation, _ = YoyoTracker().update(frame((100, 100, 12, color)), 1, ColorSettings(h_low=170, h_high=10))
            self.assertIsNotNone(observation.center)

    def test_area_filter_and_reset(self):
        tracker = YoyoTracker()
        observation, _ = tracker.update(frame((100, 100, 30, BLUE)), 0, ColorSettings(max_area=500))
        self.assertIsNone(observation.center)
        tracker.update(frame((40, 100, 10, BLUE)), 1, ColorSettings())
        tracker.reset()
        observation, _ = tracker.update(frame((280, 100, 10, BLUE)), 2, ColorSettings())
        self.assertIsNotNone(observation.center)

    def test_setting_change_reacquires(self):
        tracker = YoyoTracker()
        tracker.update(frame((40, 100, 10, BLUE)), 0, ColorSettings())
        observation, _ = tracker.update(frame((280, 100, 10, (0, 0, 255))), 33, ColorSettings(h_low=170, h_high=10))
        self.assertIsNotNone(observation.center)


if __name__ == '__main__':
    unittest.main()
