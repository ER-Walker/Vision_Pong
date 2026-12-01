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
        """Learn the background from the median of several undistorted frames.

        Args:
            camera (Camera): The camera object to capture frames from.
            n_frames (int, optional): The number of frames to use for background learning. Defaults to 30.
            warmup (int, optional): The number of initial frames to discard for camera warmup. Defaults to 10.
        """
        for _ in range(warmup):
            camera.get_current_frame()
        frames = [self._prep(camera.get_current_frame()) for _ in range(n_frames)]
        self.background = np.median(np.stack(frames), axis=0).astype(np.uint8)

    @property
    def ready(self) -> bool:
        return self.background is not None

    def mask(self, frame: MatLike) -> MatLike:
        """Return a binary mask where the foreground is white and the background is black.

        Args:
            frame (MatLike): The input frame to compute the foreground mask for.

        Returns:
            MatLike: A binary mask with the foreground as white and background as black.
        """
        diff = cv.absdiff(self._prep(frame), self.background)
        _, m = cv.threshold(diff, self.threshold, 255, cv.THRESH_BINARY)
        m = cv.morphologyEx(m, cv.MORPH_CLOSE, self.kernel, iterations=3)
        return m

    def apply(self, frame: MatLike, m: MatLike) -> MatLike:
        """Return a grayscale frame with the background filled white.

        Args:
            frame (MatLike): The input frame to process.
            m (MatLike): The binary mask indicating foreground regions.

        Returns:
            MatLike: The grayscale frame with the background filled white.
        """
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        gray[m == 0] = 255
        return gray

    def composite(self, frame: MatLike, m: MatLike, color=(40,40,40)) -> MatLike:
        """Return a color frame with the background filled with the specified color.

        Args:
            frame (MatLike): The input frame to composite.
            m (MatLike): The binary mask indicating foreground regions.
            color (tuple, optional): The color to fill the background with. Defaults to (40,40,40).

        Returns:
            MatLike: The composited color frame with the background filled.
        """
        composite_frame = np.full_like(frame, color)
        composite_frame[m > 0] = frame[m > 0]
        return composite_frame