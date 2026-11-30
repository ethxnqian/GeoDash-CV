# Geometry Dash Body Controller

Play Geometry Dash by physically jumping. A webcam tracks your nose, and when your head rises past a threshold the script presses **space**.

## How it works
1. **Calibrate:** stand still for 3 seconds while the script averages your nose height to set a baseline.
2. **Track:** MediaPipe's Pose Landmarker detects 33 body landmarks in every frame. The skeleton is drawn on screen.
3. **Jump:** when your nose rises more than `JUMP_THRESHOLD` (0.07 in normalized frame height) above the baseline, `pydirectinput` sends a space press to the game.

## How it evolved
I first tried **physics-based tracking**, which detected jumps from the movement of the body between frames. That turned out to be noisy and easily thrown off by lighting and background motion. So I switched to **machine-learned coordinate tracking** with MediaPipe's pose model. It gives stable landmark coordinates for each frame, which makes a simple threshold on nose height reliable enough to play with.

## Setup
```bash
pip install opencv-python mediapipe pydirectinput
python trackernose.py
```
The pose model downloads automatically on the first run. Open Geometry Dash, make sure the game window has focus, and jump. Press `q` in the camera window to quit.

## Tuning
- `JUMP_THRESHOLD`: lower it for smaller hops, raise it if you get false jumps.
- `COOLDOWN`: the minimum time in seconds between jump presses.
