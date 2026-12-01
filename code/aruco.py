import cv2 as cv
from cv2.aruco import Dictionary
import numpy as np


class ArucoDetector:
    def __init__(self, dictionary_id: Dictionary= cv.aruco.DICT_4X4_1000):
        """Initializes the ArucoDetector with a camera instance.

        Args:
            dictionary_id (Dictionary): The ArUco marker dictionary ID to use.
        
        Attributes:
            dictionary (cv.aruco_Dictionary): The ArUco marker dictionary.
            parameters (cv.aruco_DetectorParameters): The detector parameters.
            detector (cv.aruco_ArucoDetector): The ArUco detector instance.
        """
        self.dictionary = cv.aruco.getPredefinedDictionary(dictionary_id)
        self.parameters = cv.aruco.DetectorParameters()
        self.parameters.cornerRefinementMethod = cv.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv.aruco.ArucoDetector(self.dictionary, self.parameters)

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
  
