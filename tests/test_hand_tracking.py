import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from yoyo_tracker import main as app


def result(labels):
    return NS(hand_landmarks=[[NS(x=x, y=0.4) for _ in range(21)] for label, x in labels],
              handedness=[[NS(category_name=label, score=0.9)] for label, x in labels])


class HandTrackingTests(unittest.TestCase):
    def test_identity_survives_detection_reordering(self):
        first = app.palm_positions(result([('Left', 0.2), ('Right', 0.8)]))
        second = app.palm_positions(result([('Right', 0.8), ('Left', 0.2)]))
        self.assertEqual(first, second)
        self.assertAlmostEqual(first['Left'][0], 0.2)

    def test_empty_result_replaces_previous_hands_and_old_callbacks_are_ignored(self):
        store = app.HandResults()
        store.on_result(result([('Left', 0.2)]), None, 10)
        store.on_result(result([]), None, 20)
        store.on_result(result([('Right', 0.8)]), None, 15)
        self.assertEqual(store.snapshot().timestamp_ms, 20)
        self.assertEqual(app.palm_positions(store.snapshot().result), {})

    def test_stale_result_is_not_drawn(self):
        observation = app.Observation(0, result([('Left', 0.2)]))
        with patch.object(app.mp.tasks.vision.drawing_utils, 'draw_landmarks') as draw:
            app.draw_overlay(np.zeros((240, 640, 3), np.uint8), observation, 251, 30)
            draw.assert_not_called()

    def test_cleanup_on_model_initialization_failure(self):
        with patch.object(app.cv, 'VideoCapture') as capture, \
             patch.object(app.cv, 'destroyAllWindows') as destroy, \
             patch.object(app.mp.tasks.vision.HandLandmarker, 'create_from_options', side_effect=RuntimeError('test')):
            capture.return_value.isOpened.return_value = True
            with self.assertRaisesRegex(RuntimeError, 'test'):
                app.main()
            capture.return_value.release.assert_called_once()
            destroy.assert_called_once()


if __name__ == '__main__':
    unittest.main()
