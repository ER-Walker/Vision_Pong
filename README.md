# Vision_Pong

Vision_Pong is a webcam-controlled Pong game built with Python and OpenCV for a computer vision course final (Project B). Move an ArUco marker up and down to control the left paddle while the computer plays on the right.

## Quickstart

You'll need Python 3, a webcam, a calibration chessboard with **10 × 7 squares** (9 × 6 inner corners), and an **ArUco marker with ID 4** from the `DICT_4X4_50` dictionary.

1. From the repository root, create a virtual environment and install the dependencies. On macOS or Linux, run

   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

2. Calibrate the webcam before your first game.

   ```sh
   python code/main.py calibrate
   ```

   Keep the whole chessboard in view and move it to different positions and angles. The camera window shows the capture count. After 15 captures, the program calculates the calibration and saves it to `data/calibration.npz` for future games.

3. Start the game.

   ```sh
   python code/main.py play
   ```

   With the Pong window focused, clear the camera's view and press **b**. Once the background is learned, hold the marker facing the webcam and move it vertically to play. Press **r** to reset the score and start a new game, or **q** to quit.

## How it works

The chessboard gives the game a grid of straight lines and evenly spaced corners. By looking at that grid in different parts of the picture, the game learns how the webcam lens bends the image and can correct it during play. When you press **b**, the game also saves a view of the empty scene. It compares the live picture with that view so it can focus its search on what has appeared in front of the camera.

Your controller is the black-and-white square marked by the pattern for ID 4. The game finds its center and uses its height in the picture to position the left paddle. It smooths small jumps between readings so the paddle moves steadily. You can check the camera preview for an outline around the marker. If the game loses sight of it for more than a few frames, the rally pauses and resumes when the marker comes back into view.

The computer moves its paddle toward the ball at a limited speed. Where you hit the ball changes the return angle. A hit near the middle sends it almost straight across, while a hit near an edge sends it up or down at a steeper angle. The ball speeds up with each return until it reaches its top speed. When either player misses, the other scores a point and the next serve starts at center court.

## Team Members

- Everett Walker
- Brandon Everhart
