import cv2
import mediapipe as mp
from collections import deque

mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh

pose = mp_pose.Pose(
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

face_mesh = mp_face.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)


OFFSET = 220           
DELAY_SECONDS = 1.2
FPS = 20
DELAY_FRAMES = int(DELAY_SECONDS * FPS)

pose_buffer = deque(maxlen=DELAY_FRAMES)
hand_buffer = deque(maxlen=DELAY_FRAMES)
face_buffer = deque(maxlen=DELAY_FRAMES)


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    pose_res = pose.process(rgb)
    hand_res = hands.process(rgb)
    face_res = face_mesh.process(rgb)

  
    pose_buffer.append(
        pose_res.pose_landmarks.landmark if pose_res.pose_landmarks else None
    )

    hand_buffer.append(
        hand_res.multi_hand_landmarks if hand_res.multi_hand_landmarks else None
    )

    face_buffer.append(
        face_res.multi_face_landmarks[0].landmark
        if face_res.multi_face_landmarks else None
    )

  
    if len(pose_buffer) == DELAY_FRAMES:

        clone_pose = pose_buffer[0]
        clone_hands = hand_buffer[0]
        clone_face = face_buffer[0]

        
        if clone_pose:
            for c in mp_pose.POSE_CONNECTIONS:
                p1, p2 = clone_pose[c[0]], clone_pose[c[1]]
                x1, y1 = int(p1.x * w) + OFFSET, int(p1.y * h)
                x2, y2 = int(p2.x * w) + OFFSET, int(p2.y * h)
                cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 255), 3)

            for lm in clone_pose:
                x, y = int(lm.x * w) + OFFSET, int(lm.y * h)
                cv2.circle(frame, (x, y), 4, (255, 0, 255), -1)

       
        if clone_hands:
            for hand in clone_hands:
                for lm in hand.landmark:
                    x, y = int(lm.x * w) + OFFSET, int(lm.y * h)
                    cv2.circle(frame, (x, y), 3, (255, 255, 255), -1)

                for c in mp_hands.HAND_CONNECTIONS:
                    p1, p2 = hand.landmark[c[0]], hand.landmark[c[1]]
                    x1, y1 = int(p1.x * w) + OFFSET, int(p1.y * h)
                    x2, y2 = int(p2.x * w) + OFFSET, int(p2.y * h)
                    cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

       
        if clone_face:
            for lm in clone_face:
                x, y = int(lm.x * w) + OFFSET, int(lm.y * h)
                cv2.circle(frame, (x, y), 1, (0, 0, 255), -1)

    cv2.imshow("CLONE ONLY – FINAL", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
