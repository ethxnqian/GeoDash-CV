import os 
import time 
import urllib.request
import pydirectinput

import cv2
import mediapipe as mp 
from mediapipe.tasks import python as mp_python 
from mediapipe.tasks.python import vision as mp_vision 

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_landmarker_lite.task")

if not os.path.exists(MODEL_PATH):
    print(f"Downloading model from {MODEL_URL} to {MODEL_PATH}")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

options = mp_vision.PoseLandmarkerOptions( 
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode= mp_vision.RunningMode.VIDEO,
    num_poses=1,

)

landmarker = mp_vision.PoseLandmarker.create_from_options(options)

NOSE = 0
RIGHT_EYE_INNER = 4
RIGHT_EYE = 5
RIGHT_EYE_OUTER = 6
LEFT_EYE_INNER = 1
LEFT_EYE = 2
LEFT_EYE_OUTER = 3


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open video capture.")
    exit()

start_time = time.time()

print("Stand still for 3 seconds to calibrate...")
calib_samples = []
calib_start = time.time()

while time.time() - calib_start < 3:
    ok, frame = cap.read()
    if not ok:
        continue
    frame = cv2.flip(frame, 1)

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    timestamp_ms = int((time.time() - start_time) * 1000)
    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    if result.pose_landmarks:
        nose_y = result.pose_landmarks[0][NOSE].y
        calib_samples.append(nose_y)

    cv2.putText(frame, "Calibrating", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Pose", frame)
    cv2.waitKey(1)

baseline_y = sum(calib_samples) / len(calib_samples)
print(f"Baseline: {baseline_y:.3f}")
cv2.putText(frame, f"Baseline: {baseline_y:.3f}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

while True:
    ok, frame = cap.read()
    if not ok:
        print("Error: Could not read frame from video capture.")
        break
    
    # Convert the frame to RGB as MediaPipe expects RGB images
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    
    # Perform pose landmark detection
    timestamp_ms = int((time.time() - start_time) * 1000)
    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    if result.pose_landmarks:
        landmarks = result.pose_landmarks[0]
        h,w,_ = frame.shape

        points = [(int(p.x * w), int(p.y * h)) for p in landmarks]
        POSE_CONNECTIONS = mp_vision.PoseLandmarksConnections.POSE_LANDMARKS

        for connection in POSE_CONNECTIONS:
            cv2.line(frame, points[connection.start], points[connection.end], (180, 105, 255), 2)

        for i, point  in enumerate(landmarks):
            px,py = int(point.x *w) , int(point.y *h)

            color = (0, 255, 0)  if i == NOSE else (0, 255,0)
            cv2.circle(frame, (px, py), 5, color, -1)
        
    
        nose_y = landmarks[NOSE].y 
        cv2.putText(frame, f"Nose Y Coordinate: {nose_y:.3f}", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1 , (180, 105, 255), 2)
        cv2.putText(frame, f"Sexy Asian Man", (400, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (180, 105, 255), 2)
    
   
        
    JUMP_THRESHOLD = 0.07
    COOLDOWN = 0.05
    last_jump_time = 0

    rise = baseline_y - nose_y

    cv2.putText(frame, f"jump diff: {rise:.3f} ", (60, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (180, 105, 255), 2)
    cv2.putText(frame, f"baseline: {baseline_y:.3f}", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    if rise > JUMP_THRESHOLD:
        now = time.time()
        if now - last_jump_time > COOLDOWN:
            pydirectinput.press("space")
            last_jump_time = now
    
    cv2.imshow("Geo dash human input", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

   

    


cap.release()
cv2.destroyAllWindows()