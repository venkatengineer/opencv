import cv2
import mediapipe as mp
import numpy as np
import winsound
import time

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

buttons = [
    ["7", "8", "9", "/"],
    ["4", "5", "6", "*"],
    ["1", "2", "3", "-"],
    ["C", "0", "=", "+"]
]

output_text = ""
highlight_button = None
highlight_time = 0


def draw_calculator(img):
    global highlight_button, highlight_time
    h, w, _ = img.shape
    button_w = w // 4
    button_h = h // 5

    for i in range(4):
        for j in range(4):
            x1 = j * button_w
            y1 = (i + 1) * button_h
            x2 = x1 + button_w
            y2 = y1 + button_h

            # Highlight animation
            if highlight_button == (i, j) and time.time() - highlight_time < 0.18:
                color = (0, 255, 0)
            else:
                color = (255, 150, 0)

            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
            cv2.putText(img, buttons[i][j], (x1 + 50, y1 + 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)


def detect_button(x, y, w, h):
    button_w = w // 4
    button_h = h // 5
    row = (y // button_h) - 1
    col = x // button_w
    if 0 <= row < 4 and 0 <= col < 4:
        return row, col, buttons[row][col]
    return None, None, None


cap = cv2.VideoCapture(0)
was_pinched = False

with mp_hands.Hands(min_detection_confidence=0.7,
                    min_tracking_confidence=0.7) as hands:

    while cap.isOpened():
        success, img = cap.read()
        img = cv2.flip(img, 1)
        h, w, _ = img.shape

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = hands.process(img_rgb)

        draw_calculator(img)
        cv2.putText(img, output_text, (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 5)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(img, hand_landmarks,
                                          mp_hands.HAND_CONNECTIONS)

                index_tip = hand_landmarks.landmark[8]
                thumb_tip = hand_landmarks.landmark[4]

                x1, y1 = int(index_tip.x * w), int(index_tip.y * h)
                x2, y2 = int(thumb_tip.x * w), int(thumb_tip.y * h)

                distance = np.hypot(x2 - x1, y2 - y1)
                pinch_active = distance < 30

                # Gesture color feedback
                color = (0, 0, 255) if pinch_active else (0, 255, 0)
                cv2.circle(img, (x1, y1), 14, color, -1)

                # Trigger ONCE only
                if pinch_active and not was_pinched:
                    row, col, key = detect_button(x1, y1, w, h)
                    if key:
                        highlight_button = (row, col)
                        highlight_time = time.time()

                        # ✅ Built-in system beep
                        winsound.Beep(800, 120)

                        if key == "C":
                            output_text = ""
                        elif key == "=":
                            try:
                                output_text = str(eval(output_text))
                            except:
                                output_text = "Error"
                        else:
                            output_text += key

                was_pinched = pinch_active

        cv2.imshow("Gesture Calculator", img)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
            break

cap.release()
cv2.destroyAllWindows()
    