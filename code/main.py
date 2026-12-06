import argparse
import time

import cv2 as cv
import numpy as np

from aruco import ArucoDetector
from camera import Camera
from calibration import Calibration
from background import BackgroundSubtractor
from tracker import MarkerTracker
from game import Pong

CHESSBOARD_SIZE = (9, 6)  # Example chessboard size
SQUARE_SIZE = 1.0  # Example square size in your preferred unit
MAX_DT = 0.05 # cap on physics time

def marker_to_game(y_pixel: float, cam_height: int, game_height: int, margin: float = 0.15) -> float:
    """Convert a marker's y-coordinate in the camera frame to the game coordinate system.

    Args:
        y_pixel (float): The y-coordinate of the marker in the camera frame.
        cam_height (int): The height of the camera frame in pixels.
        game_height (int): The height of the game area.
        margin (float, optional): The margin to consider at the top and bottom of the camera frame. Defaults to 0.15.

    Returns:
        float: The corresponding y-coordinate in the game coordinate system.
    """
    t = (y_pixel / cam_height) / (1 - 2 * margin)
    return float(np.clip(t, 0.0, 1.0) * game_height)

def calibrate():
    cam = Camera()
    images = cam.auto_capture(CHESSBOARD_SIZE)
    Calibration.calibrate_camera(CHESSBOARD_SIZE, SQUARE_SIZE, images)
    print("Calibration successful. Parameters saved to file.")

def record_frame(frame: np.ndarray, writer: cv.VideoWriter) -> None:
    """Append a BGR frame to output.avi, opening the writer on the first frame."""
    if not writer.isOpened():
        height, width = frame.shape[:2]
        if not writer.open("output.avi", cv.VideoWriter_fourcc(*"MJPG"), 30.0, (width, height)):
            raise OSError("Could not open output.avi for recording")
    writer.write(frame)


def play(debug: bool = False, record: bool = False) -> None:
    cam = Camera()
    cam.open()
    cam.enable_undistortion()
    detector = ArucoDetector(marker_id=4)
    bg = BackgroundSubtractor()
    tracker = MarkerTracker()
    game = Pong()

    print("Clear the scene and press 'b' to learn the background. 'r' resets the game, 'q' quits.")

    last = start = time.perf_counter()
    fps, n_frames = 0.0, 0
    writer = cv.VideoWriter() if record else None

    try:
        while True:
            frame = cam.get_current_frame()

            # Background Subtraction & Marker Detection
            if bg.ready:
                fg = bg.mask(frame)
                corners, ids = detector.detect_markers(bg.apply(frame, fg))
                display = bg.composite(frame, fg)
                if debug:
                    cv.imshow("Foreground mask", fg)
            else:
                corners, ids = detector.detect_markers(frame) # no background subtaction
                display = frame.copy()
            if ids is not None:
                cv.aruco.drawDetectedMarkers(display, corners, ids)
            tracker.update(detector.locate(corners, ids))

            # Timing
            now = time.perf_counter()
            raw_dt = now - last
            last = now
            dt = min(raw_dt, MAX_DT)
            if raw_dt > 0:
                fps = 0.9 * fps + 0.1 / raw_dt if fps else 1.0 / raw_dt
            n_frames += 1

            # Game
            if not bg.ready:
                message = "Clear the scene, then press 'b' to learn the background."
            elif not tracker.visible:
                message = "Show the paddle marker."
            else:
                message = None
                game.update(marker_to_game(tracker.y, frame.shape[0], game.HEIGHT), dt)

            canvas = game.draw(cam_preview=display, message=message)
            cv.putText(canvas, f"{fps:4.1f} fps", (10, game.HEIGHT - 10),
                       cv.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1)
            if writer is not None:
                record_frame(canvas, writer)
            cv.imshow("Pong", canvas)

            # Input
            key = cv.waitKey(1) & 0xFF
            if key == ord('b'):
                bg.learn(cam)
                last = time.perf_counter()  # don't count the learning pause as a frame
                print("Background learned.")
            elif key == ord('r'):
                game = Pong()
            elif key == ord('q'):
                break
    finally:
        if writer is not None:
            writer.release()
        elapsed = time.perf_counter() - start
        if n_frames and elapsed > 0:
            print(f"Average frame rate: {n_frames / elapsed:.1f} fps over {n_frames} frames")
        cam.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CV Final Project: Vision_Pong",
        epilog=("modes:\n"
        "  calibrate  Capture chessboard images and save intrinsic\n"
        "             calibration to data/calibration.npz\n"
        "  play       Launch the game using the saved calibration"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("mode", choices=["calibrate", "play"], help="Mode to run the program in")
    parser.add_argument("--record", action="store_true", help="Record the Pong window to output.avi during play")
    args = parser.parse_args()

    if args.mode == "calibrate":
        calibrate()
    elif args.mode == "play":
        play(record=args.record)
