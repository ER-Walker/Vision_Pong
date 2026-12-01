from camera import Camera
from aruco import ArucoDetector
from calibration import Calibration
from background import BackgroundSubtractor
import argparse
import cv2 as cv

def calibrate():
    cam = Camera()
    images = cam.auto_capture((9, 6))
    chessboard_size = (9, 6)  # Example chessboard size
    square_size = 1.0  # Example square size in your preferred unit
    # TODO: Correct square size once determine actual size
    Calibration.calibrate_camera(chessboard_size, square_size, images)
    print("Calibration successful. Parameters saved to file.")
    cam.view_undistorted()

def play():
    #TODO: Implement game logic using ArUco marker detection
    # Current code is just for testing features
    cam = Camera()
    cam.open()
    cam.enable_undistortion()
    detector = ArucoDetector()
    bg = BackgroundSubtractor()
    print("Clear the scene for background subtraction. Press 'b' to learn the background")
    try:
        while True:
            frame = cam.get_current_frame()
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

            if bg.ready:
                fg = bg.mask(frame)
                corners, ids = detector.detect_markers(bg.apply(frame, fg))
                display = bg.composite(frame, fg)
                cv.imshow('Foreground mask', fg)
            else:
                corners, ids = detector.detect_markers(gray) # no background yet: use full frame
                display = frame.copy()
            if ids is not None:
                cv.aruco.drawDetectedMarkers(display, corners, ids)
            cv.imshow("Game", display)

            key = cv.waitKey(1) & 0xFF
            if key == ord('b'):
                bg.learn(cam)
                print("Background learned.")
            elif key == ord('q'):
                break
    finally:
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
    args = parser.parse_args()

    if args.mode == "calibrate":
        calibrate()
    elif args.mode == "play":
        play()
