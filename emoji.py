import cv2
from fer import FER
from collections import deque
import numpy as np

# Map emotions to emoji image paths (adjust the paths as needed)
emotion_emoji_paths = {
    "angry": "emojis/angry.png",
    "disgust": "emojis/disgust.png",
    "fear": "emojis/fear.png",
    "happy": "emojis/happy.png",
    "sad": "emojis/sad.png",
    "surprise": "emojis/surprise.png",
    "neutral": "emojis/neutral.png"
}

# Load and resize emoji images
def load_emojis():
    emojis = {}
    for emotion, path in emotion_emoji_paths.items():
        emoji_img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if emoji_img is not None:
            emoji_img = cv2.resize(emoji_img, (64, 64))
            emojis[emotion] = emoji_img
        else:
            print(f"Warning: Emoji image for {emotion} not found at {path}")
    return emojis

def overlay_image_alpha(img, img_overlay, x, y, alpha_mask):
    y1, y2 = max(0, y), min(img.shape[0], y + img_overlay.shape[0])
    x1, x2 = max(0, x), min(img.shape[1], x + img_overlay.shape[1])
    y1o, y2o = max(0, -y), min(img_overlay.shape[0], img.shape[0] - y)
    x1o, x2o = max(0, -x), min(img_overlay.shape[1], img.shape[1] - x)
    for c in range(3):  # RGB channels only
        img[y1:y2, x1:x2, c] = alpha_mask[y1o:y2o, x1o:x2o] * img_overlay[y1o:y2o, x1o:x2o, c] + \
                               (1 - alpha_mask[y1o:y2o, x1o:x2o]) * img[y1:y2, x1:x2, c]

emojis = load_emojis()
detector = FER(mtcnn=True)

cap = cv2.VideoCapture(0)
frame_count = 0

# Dictionary to store bounding box history per face index (only using first face here)
box_history = deque(maxlen=5)
emotion_label = ""

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # Process every 3rd frame to save computation
    if frame_count % 3 == 0:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = detector.detect_emotions(rgb_frame)

        if results:
            # Take first detected face
            (x, y, w, h) = results[0]["box"]
            emotions = results[0]["emotions"]
            dominant_emotion = max(emotions, key=emotions.get)

            # Add the box to the history for smoothing
            box_history.append((x, y, w, h))
            emotion_label = dominant_emotion
        else:
            # If no face detected, keep previous box and emotion or clear after some frames
            if len(box_history) == 0:
                emotion_label = ""

    # If box history is not empty, calculate averaged box for stable display
    if len(box_history) > 0:
        avg_box = tuple(int(sum(coord) / len(box_history)) for coord in zip(*box_history))
        x, y, w, h = avg_box

        # Draw averaged bounding box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        if emotion_label:
            cv2.putText(frame, emotion_label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (255, 0, 0), 2)

            # Overlay corresponding emoji
            if emotion_label in emojis:
                emoji_img = emojis[emotion_label]
                if emoji_img.shape[2] == 4:
                    alpha_mask = emoji_img[:, :, 3] / 255.0
                    overlay_image_alpha(frame, emoji_img[:, :, :3], x + w, y, alpha_mask)
                else:
                    h_emoji, w_emoji = emoji_img.shape[:2]
                    frame[y:y+h_emoji, x+w:x+w+w_emoji] = emoji_img

    cv2.imshow("Stable Emotion Detection with Emoji", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
