"""Full-frame color tracking; coordinates are unmirrored image pixels."""
from dataclasses import dataclass
from math import hypot

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class ColorSettings:
    h_low: int = 90
    h_high: int = 130
    s_low: int = 100
    v_low: int = 60
    min_area: int = 30
    max_area: int = 10000


@dataclass(frozen=True)
class YoyoObservation:
    timestamp_ms: int
    center: tuple[float, float] | None
    radius: float = 0.0
    area: float = 0.0


class YoyoTracker:
    def __init__(self):
        self._previous = None
        self._settings = None
        self._kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))

    def reset(self):
        self._previous = None

    def update(self, frame, timestamp_ms, settings):
        if settings != self._settings:
            self.reset()
            self._settings = settings
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        lower = (settings.h_low, settings.s_low, settings.v_low)
        upper = (settings.h_high, 255, 255)
        if settings.h_low <= settings.h_high:
            mask = cv.inRange(hsv, lower, upper)
        else:  # Hue wraps around zero, useful for red yo-yos.
            mask = cv.bitwise_or(cv.inRange(hsv, lower, (179, 255, 255)),
                                 cv.inRange(hsv, (0, settings.s_low, settings.v_low), upper))
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, self._kernel)
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, self._kernel)
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in contours:
            area = cv.contourArea(contour)
            if not max(1, settings.min_area) <= area <= settings.max_area:
                continue
            moments = cv.moments(contour)
            if moments['m00'] <= 0:
                continue
            center = (moments['m10'] / moments['m00'], moments['m01'] / moments['m00'])
            _, radius = cv.minEnclosingCircle(contour)
            candidates.append(YoyoObservation(timestamp_ms, center, radius, area))

        previous = self._previous
        if previous is not None and not 0 <= timestamp_ms - previous.timestamp_ms <= 250:
            self.reset()
            previous = None
        if previous is not None:
            # Allow faster travel as elapsed time grows; reject distant distractors.
            dt = (timestamp_ms - previous.timestamp_ms) / 1000
            gate = max(30, hypot(*frame.shape[:2]) * (0.05 + 2 * dt))
            distance = lambda candidate: hypot(candidate.center[0] - previous.center[0],
                                                candidate.center[1] - previous.center[1])
            candidates = [candidate for candidate in candidates if distance(candidate) <= gate]
            selected = min(candidates, key=distance) if candidates else None
        else:
            selected = max(candidates, key=lambda candidate: candidate.area) if candidates else None
        if selected is not None:
            self._previous = selected
        # Never return the previous position as a fresh measurement on a miss.
        return selected or YoyoObservation(timestamp_ms, None), mask


class ColorControls:
    window = 'Yo-yo color mask'
    sliders = (('H low', 'h_low', 179), ('H high', 'h_high', 179),
               ('S min', 's_low', 255), ('V min', 'v_low', 255),
               ('Area min', 'min_area', 10000), ('Area max', 'max_area', 50000))

    def __init__(self):
        cv.namedWindow(self.window, cv.WINDOW_NORMAL)
        self._preview = None
        defaults = ColorSettings()
        for name, field, maximum in self.sliders:
            cv.createTrackbar(name, self.window, getattr(defaults, field), maximum, lambda value: None)

    def read(self):
        return ColorSettings(**{field: cv.getTrackbarPos(name, self.window)
                                for name, field, _ in self.sliders})

    def set_preview(self, frame):
        """Keep clean pixels corresponding to the mirrored image shown to the user."""
        self._preview = cv.flip(frame, 1)

    def on_mouse(self, event, x, y, flags, param):
        if event != cv.EVENT_LBUTTONDOWN or self._preview is None:
            return
        height, width = self._preview.shape[:2]
        if not (0 <= x < width and 0 <= y < height):
            return
        patch = self._preview[max(0, y - 2):min(height, y + 3),
                              max(0, x - 2):min(width, x + 3)]
        # Median BGR suppresses isolated noisy pixels without averaging hue across red's wrap.
        pixel = np.median(patch.reshape(-1, 3), axis=0).astype(np.uint8)
        h, saturation, value = (int(v) for v in cv.cvtColor(
            pixel.reshape(1, 1, 3), cv.COLOR_BGR2HSV)[0, 0])
        values = {'H low': (h - 10) % 180, 'H high': (h + 10) % 180,
                  'S min': max(0, saturation - 60), 'V min': max(0, value - 60)}
        for name, value in values.items():
            cv.setTrackbarPos(name, self.window, value)

    def draw_swatch(self, display, settings):
        # A representative hue, not an exact depiction of every accepted S/V value.
        hue = (settings.h_low + ((settings.h_high - settings.h_low) % 180) / 2) % 180
        color = tuple(int(v) for v in cv.cvtColor(
            np.uint8([[[int(hue), 255, 255]]]), cv.COLOR_HSV2BGR)[0, 0])
        bottom = display.shape[0] - 10
        cv.rectangle(display, (10, bottom - 30), (50, bottom), color, -1)
        cv.rectangle(display, (10, bottom - 30), (50, bottom), (255, 255, 255), 1)
        text = 'Target hue | Click yo-yo to pick color'
        cv.putText(display, text, (60, bottom - 8), cv.FONT_HERSHEY_SIMPLEX,
                   0.5, (0, 0, 0), 3)
        cv.putText(display, text, (60, bottom - 8), cv.FONT_HERSHEY_SIMPLEX,
                   0.5, (255, 255, 255), 1)
