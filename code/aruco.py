import cv2 as cv
from cv2.aruco import Dictionary
import numpy as np
from typing import NamedTuple, Optional

class MarkerReading(NamedTuple):
    ids: list[int]                # every marker ID detected this frame
    center: Optional[np.ndarray]  # (x, y) pixel center of the paddle marker, or None

class ArucoDetector:
    def __init__(self, dictionary_id: Dictionary= cv.aruco.DICT_4X4_50, marker_id: int = 0):
        """Initializes the ArucoDetector with a camera instance and marker ID.

        Args:
            dictionary_id (Dictionary): The ArUco marker dictionary ID to use.
            marker_id (int): The ID of the specific marker to track.
        
        Attributes:
            dictionary (cv.aruco_Dictionary): The ArUco marker dictionary.
            parameters (cv.aruco_DetectorParameters): The detector parameters.
            detector (cv.aruco_ArucoDetector): The ArUco detector instance.
        """
        self.dictionary = cv.aruco.getPredefinedDictionary(dictionary_id)
        self.parameters = cv.aruco.DetectorParameters()
        self.parameters.cornerRefinementMethod = cv.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv.aruco.ArucoDetector(self.dictionary, self.parameters)
        self.marker_id = marker_id

    def detect_markers(self, frame) -> tuple[list[np.ndarray], np.ndarray]:
        """Detects ArUco markers in a given frame.

        Args:
            frame (MatLike): A grayscale or BGR input frame.

        Returns:
            Tuple[List[np.ndarray], np.ndarray]: A tuple containing the detected corners and IDs.
        """
        gray = frame if frame.ndim == 2 else cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        return corners, ids

    def locate(self, corners: list[np.ndarray], ids: Optional[np.ndarray]) -> MarkerReading:
        """Find the paddle marker among this frame's detections.

        Args:
            corners (list[np.ndarray]): The detected marker corners.
            ids (np.ndarray): The detected marker IDs.

        Returns:
            MarkerReading: The reading for the paddle marker, including all detected IDs and the center of the paddle marker if found.
        """
        if ids is None:
            return MarkerReading([], None)
        ids = ids.ravel().tolist()
        matches = [i for i, m in enumerate(ids) if m == self.marker_id]
        if len(matches) != 1:  # absent, or an ambiguous duplicate
            return MarkerReading(ids, None)
        return MarkerReading(ids, corners[matches[0]].reshape(4, 2).mean(axis=0))
  
