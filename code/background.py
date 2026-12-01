import cv2 as cv
from cv2.typing import MatLike
import numpy as np
from camera import Camera

class BackgroundSubtractor:
    def __init__(self, threshold: int = 30, kernel_size: int = 5):
        self.background = None
        self.threshold = threshold
        self.kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (kernel_size, kernel_size))

    @staticmethod
    def _prep(frame) -> MatLike:
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        blurred = cv.GaussianBlur(gray, (5, 5), 0)
        return blurred

    def learn(self, camera: Camera, n_frames: int = 30, warmup: int = 10) -> None:
        """Learn the background from the median of several undistorted frames."""
        for _ in range(warmup):
            camera.get_current_frame()
        frames = [self._prep(camera.get_current_frame()) for _ in range(n_frames)]
        self.background = np.median(np.stack(frames), axis=0).astype(np.uint8)

    @property
    def ready(self) -> bool:
        return self.background is not None

    def mask(self, frame) -> MatLike:
        """Return a binary mask where the foreground is white and the background is black."""
        diff = cv.absdiff(self._prep(frame), self.background)
        _, m = cv.threshold(diff, self.threshold, 255, cv.THRESH_BINARY)
        m = cv.morphologyEx(m, cv.MORPH_CLOSE, self.kernel, iterations=3)
        return m

    def apply(self, frame, m) -> MatLike:
        """Return a grayscale frame with the background filled white."""
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        gray[m == 0] = 255
        return gray

    def composite(self, frame, m, color=(40,40,40)) -> MatLike:
        """Return a color frame with the background filled with the specified color."""
        composite_frame = np.full_like(frame, color)
        composite_frame[m > 0] = frame[m > 0]
        return composite_frame