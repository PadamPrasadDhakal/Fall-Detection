from flask import Flask, render_template, Response, jsonify
import cv2
import mediapipe as mp
import time
import math

app = Flask(__name__)

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

cap = cv2.VideoCapture(0)

fall_status = False
possible_fall = False
last_fall_time = 0


def detect_tilt_fall(landmarks):
  global fall_status, possible_fall, last_fall_time

  left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
  right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]

  dx = right_shoulder.x - left_shoulder.x
  dy = right_shoulder.y - left_shoulder.y

  if dx == 0:
    return

  angle = abs(math.degrees(math.atan(dy / dx)))
  possible_fall = False

  if angle >= 50:
    fall_status = True
    last_fall_time = time.time()
  elif angle >= 20:
    possible_fall = True


def generate_frames():
  global fall_status, possible_fall

  while True:
    success, frame = cap.read()
    if not success:
      break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)

    if result.pose_landmarks:
      detect_tilt_fall(result.pose_landmarks.landmark)

    if fall_status:
      cv2.putText(
        frame,
        'FALL DETECTED!',
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (0, 0, 255),
        3
      )
    elif possible_fall:
      cv2.putText(
        frame,
        'POSSIBLE FALL',
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (0, 255, 255),
        3
      )

    if fall_status and time.time() - last_fall_time > 5:
      fall_status = False

    ret, buffer = cv2.imencode('.jpg', frame)
    frame = buffer.tobytes()

    yield (
      b'--frame\r\n'
      b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n'
    )


@app.route('/')
def index():
  return render_template('index.html')


@app.route('/video')
def video():
  return Response(
    generate_frames(),
    mimetype='multipart/x-mixed-replace; boundary=frame'
  )


@app.route('/status')
def status():
  return jsonify({
    'fall': fall_status,
    'possible_fall': possible_fall
  })


if __name__ == '__main__':
  app.run(debug=True)
