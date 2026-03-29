# hand-generator
import cv2
import mediapipe as mp
from pynput.keyboard import Key, Controller
import time

keyboard = Controller()

mp_draw = mp.solutions.drawing_utils 
mp_hand = mp.solutions.hands
hands = mp_hand.Hands(min_detection_confidence = 0.5, min_tracking_confidence=0.5)

INDEX_TIP_ID = 8
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)


DEADZONE = 60
FRAMES_REQUIRED = 3
last_action = "neutral"
action_frame_count = 0

def perform_action(action):
    if action == "left":
        keyboard.press(Key.left)
        keyboard.release(Key.right)
    elif action == "right":
        keyboard.press(Key.right)
        keyboard.release(Key.left)
    else: # neutral
        keyboard.press(Key.left)
        keyboard.release(Key.right)


print("Starting... Move your hand or index finger any one to control")
try:
    while True:
        success, img = cap.read()
        if not success:
            break
        img = cv2.flip(img, 1)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        # img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        height,width = img.shape[:2]
        cx = width // 2
        cv2.line(img, (cx, 0), (cx, height), (200,200,200), 1)
        # cv2.putText(img, "Move your hand", (10,20), cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),1)

        detected_action = "neutral"

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hand.HAND_CONNECTIONS)

            lm = hand_landmarks.landmark[INDEX_TIP_ID]
            ix, iy = int(lm.x * width), int(lm.y * height)
            cv2.circle(img, (ix, iy),8,(0, 255, 0),-1)

            if ix < cx - DEADZONE:
                detected_action = "left"
            elif ix > cx + DEADZONE:
                detected_action = "right"
            else:
                detected_action = "neutral"

            cv2.putText(img, f"Index X:{ix}",(10,45),cv2.FONT_HERSHEY_SIMPLEX, 0.6,(200,200,0),1)
            cv2.putText(img, f"Action X:{detected_action}",(10,70),cv2.FONT_HERSHEY_SIMPLEX, 0.6,(0,255,0),2)
        
        
        if detected_action == last_action:
            action_frame_count = 0
        else:
            action_frame_count += 1
        if action_frame_count >= FRAMES_REQUIRED:
            last_action = detected_action
            perform_action(last_action)
            action_frame_count = 0

        cv2.imshow("HAND GESTURE CONTROL", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    pass
finally:
    keyboard.release(Key.left)
    keyboard.release(Key.right)
    cap.release()
    cv2.destroyAllWindows()
