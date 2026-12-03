from enum import Enum, auto
from aruco import MarkerReading

class MarkerStatus(Enum):
    NONE = auto()
    ONE = auto()
    MULTIPLE = auto()

class MarkerTracker:
    def __init__(self, responsiveness: float = 0.5, max_missing: int = 5):
        self.responsiveness = responsiveness  # weight of new measurement; 1.0 = raw
        self.max_missing = max_missing        # frames to hold position before "lost"
        self.y = None                         # smoothed pixel Y; None when lost
        self.missing = 0
        self.status = None

    @property
    def visible(self) -> bool:
        """Check if the marker is currently visible.

        Returns:
            bool: True if the marker is visible, False otherwise.
        """
        return self.y is not None

    def update(self, reading: MarkerReading) -> None:
        """Update the tracker with a new marker reading.

        Args:
            reading (MarkerReading): The latest reading for the paddle marker.

        Returns:
            None
        """
        if reading.center is not None:
            new_y = float(reading.center[1])
            # Snap on (re)acquire instead of sliding from a stale position
            self.y = new_y if self.y is None else self.y + self.responsiveness * (new_y - self.y)
            self.missing = 0
        else:
            self.missing += 1
            if self.missing > self.max_missing:
                self.y = None

        if len(reading.ids) > 1:
            status = MarkerStatus.MULTIPLE
        else:
            status = MarkerStatus.ONE if self.visible else MarkerStatus.NONE
        if status != self.status:
            self._report(status, reading.ids)
            self.status = status

    @staticmethod
    def _report(status: MarkerStatus, ids: list[int]) -> None:
        """Report the current marker status.

        Args:
            status (MarkerStatus): The current status of the marker.
            ids (list[int]): The list of detected marker IDs.

        Returns:
            None
        """
        if status is MarkerStatus.NONE:
            extra = f" (other IDs seen: {ids})" if ids else ""
            print(f"Paddle marker not visible{extra}")
        elif status is MarkerStatus.MULTIPLE:
            print(f"Multiple markers visible: {ids}; expected only one")
        else:
            print("Paddle marker tracked")