import cv2
import mediapipe as mp
import pygame

# Initialize pygame mixer
pygame.mixer.init()
pygame.mixer.music.load("song.mp3")

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Open camera
cap = cv2.VideoCapture(0)

with mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7) as hands:
    music_playing = False

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue

        # Flip image for selfie view and convert color
        image = cv2.flip(image, 1)
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_image)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Get finger states
                finger_tips = [8, 12, 16, 20]  # Index, Middle, Ring, Pinky
                thumb_tip = 4
                finger_up = []

                for tip in finger_tips:
                    # Compare y of tip and pip joint
                    if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
                        finger_up.append(1)
                    else:
                        finger_up.append(0)

                # Count number of fingers up
                total_fingers = sum(finger_up)

                cv2.putText(image, f'Fingers: {total_fingers}', (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
                

                # If 4 fingers up, play music
                if total_fingers == 4:
                    if not music_playing:
                        pygame.mixer.music.play(-1)
                        music_playing = True
            
                else:
                    if(total_fingers==5):
                        music_playing= False
                    if music_playing:
                        pygame.mixer.music.stop()
                        music_playing = False

        cv2.imshow('Finger Music Control', image)

        if cv2.waitKey(5) & 0xFF == 27:  # Press 'Esc' to exit
            break

cap.release()
cv2.destroyAllWindows()
