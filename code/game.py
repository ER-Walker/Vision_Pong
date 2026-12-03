import cv2 as cv
import numpy as np
from typing import Optional
from cv2.typing import MatLike

class Pong:
    WIDTH, HEIGHT = 800, 600  #game dimensions
    PADDLE_WIDTH, PADDLE_HEIGHT = 12, 90  #paddle dimensions
    BALL_RADIUS = 8  #ball dimensions
    PLAYER_X, CPU_X = 30, 770  #player and CPU paddle x-coordinates
    CPU_SPEED = 260
    MAX_BOUNCE = np.radians(55) #maximum bounce angle for the ball

    # Display settings
    FONT = cv.FONT_HERSHEY_SIMPLEX
    BG_COLOR = (20, 20, 20)
    FG_COLOR = (230, 230, 230)
    DIM_COLOR = (90, 90, 90)
    INSET_W, INSET_H = 200, 150   # 4:3, matching the 800x600 camera frame

    def __init__(self):
        self.player_y = self.cpu_y = self.HEIGHT / 2
        self.score = [0, 0]  # [player_score, cpu_score]
        self._serve(direction=1)  # initial serve direction, 1 for player, -1 for CPU

    def _serve(self, direction: int) -> None:
        """Serve the ball in the specified direction.

        Args:
            direction (int): +1 to serve towards the player, -1 to serve towards the CPU.
        """
        self.ball = np.array([self.WIDTH / 2, self.HEIGHT / 2], float)
        a = np.random.uniform(-0.5, 0.5)
        self.vel = 320 * np.array([direction * np.cos(a), np.sin(a)])

    def update(self, paddle_y: float, dt: float) -> None:
        """Update the game state for the current frame.

        Args:
            paddle_y (float): y-coordinate of the player's paddle.
            dt (float): time delta since the last update.
        """
        half = self.PADDLE_HEIGHT / 2
        self.player_y = np.clip(paddle_y, half, self.HEIGHT - half)
        step = np.clip(self.ball[1] - self.cpu_y, -self.CPU_SPEED * dt, self.CPU_SPEED * dt)
        self.cpu_y = np.clip(self.cpu_y + step, half, self.HEIGHT - half)

        # Substep so the ball never moves more than its radius per step
        n = max(1, int(np.ceil(np.linalg.norm(self.vel) * dt / self.BALL_RADIUS)))
        for _ in range(n):
            self.ball += self.vel * (dt / n)
            if not self.BALL_RADIUS <= self.ball[1] <= self.HEIGHT - self.BALL_RADIUS:      # walls
                self.vel[1] *= -1
                self.ball[1] = np.clip(self.ball[1], self.BALL_RADIUS, self.HEIGHT - self.BALL_RADIUS)
            self._paddle_hit(self.PLAYER_X, self.player_y, direction=+1)
            self._paddle_hit(self.CPU_X, self.cpu_y, direction=-1)

        if self.ball[0] < 0:
            self.score[1] += 1; self._serve(direction=1)
        elif self.ball[0] > self.WIDTH:
            self.score[0] += 1; self._serve(direction=-1)

    def _paddle_hit(self, px: float, py: float, direction: int) -> None:
        """Check if the ball hits the paddle and update its velocity accordingly.

        Args:
            px (float): x-coordinate of the paddle.
            py (float): y-coordinate of the paddle.
            direction (int): +1 if the paddle is on the left, -1 if on the right.
        """
        if np.sign(self.vel[0]) == direction:                    # already moving away
            return
        if abs(self.ball[0] - px) > self.BALL_RADIUS + self.PADDLE_WIDTH / 2:
            return
        offset = (self.ball[1] - py) / (self.PADDLE_HEIGHT / 2)       # -1 (top) .. +1 (bottom)
        if abs(offset) > 1:
            return
        speed = min(np.linalg.norm(self.vel) * 1.05, 900)        # speed up each rally
        angle = offset * self.MAX_BOUNCE                         # edge hits deflect more
        self.vel = speed * np.array([direction * np.cos(angle), np.sin(angle)])  

    def draw(self, cam_preview: Optional[MatLike] = None, message: Optional[str] = None) -> MatLike:
        """Render the current game state to a new canvas.

        Args:
            cam_preview (MatLike, optional): Camera frame to show as a small inset. Defaults to None.
            message (str, optional): Centered status text, e.g. while paused. Defaults to None.

        Returns:
            MatLike: The rendered BGR canvas of size (H, W, 3).
        """
        canvas = np.full((self.HEIGHT, self.WIDTH, 3), self.BG_COLOR, np.uint8)

        # Dashed center line
        for y in range(0, self.HEIGHT, 30):
            cv.line(canvas, (self.WIDTH // 2, y), (self.WIDTH // 2, y + 15), self.DIM_COLOR, 2)

        # Camera inset (drawn before the game objects so the ball stays visible over it)
        if cam_preview is not None:
            inset = cv.resize(cam_preview, (self.INSET_W, self.INSET_H), interpolation=cv.INTER_AREA)
            x0 = (self.WIDTH - self.INSET_W) // 2
            y0 = self.HEIGHT - self.INSET_H - 10
            canvas[y0:y0 + self.INSET_H, x0:x0 + self.INSET_W] = inset
            cv.rectangle(canvas, (x0 - 1, y0 - 1), (x0 + self.INSET_W, y0 + self.INSET_H),
                         self.DIM_COLOR, 1)

        # Paddles
        for x, y in ((self.PLAYER_X, self.player_y), (self.CPU_X, self.cpu_y)):
            top_left = (int(x - self.PADDLE_WIDTH / 2), int(y - self.PADDLE_HEIGHT / 2))
            bottom_right = (int(x + self.PADDLE_WIDTH / 2), int(y + self.PADDLE_HEIGHT / 2))
            cv.rectangle(canvas, top_left, bottom_right, self.FG_COLOR, cv.FILLED)

        # Ball
        cv.circle(canvas, (int(self.ball[0]), int(self.ball[1])), self.BALL_RADIUS,
                  self.FG_COLOR, cv.FILLED, cv.LINE_AA)

        # Scores, centered in each half (player left, CPU right)
        for i, s in enumerate(self.score):
            text = str(s)
            (tw, _), _ = cv.getTextSize(text, self.FONT, 1.5, 3)
            x = self.WIDTH * (1 + 2 * i) // 4 - tw // 2
            cv.putText(canvas, text, (x, 60), self.FONT, 1.5, self.FG_COLOR, 3, cv.LINE_AA)

        # Status message in a box so it stays readable over the ball and center line
        if message:
            (tw, th), _ = cv.getTextSize(message, self.FONT, 0.9, 2)
            x, y = (self.WIDTH - tw) // 2, self.HEIGHT // 2
            cv.rectangle(canvas, (x - 15, y - th - 15), (x + tw + 15, y + 15), self.BG_COLOR, cv.FILLED)
            cv.rectangle(canvas, (x - 15, y - th - 15), (x + tw + 15, y + 15), self.DIM_COLOR, 1)
            cv.putText(canvas, message, (x, y), self.FONT, 0.9, self.FG_COLOR, 2, cv.LINE_AA)

        return canvas  