import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
from tensorflow.keras.applications import MobileNetV2

# Load pre-trained ImageNet model
model = MobileNetV2(weights='imagenet')

# Start Webcam
cap = cv2.VideoCapture(0)

elephant_labels = ["African_elephant", "Indian_elephant", "tusker"]

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Prepare image for model
    img = cv2.resize(frame, (224, 224))
    img = preprocess_input(np.expand_dims(img, axis=0))

    # Prediction
    preds = model.predict(img)
    decoded = decode_predictions(preds, top=3)[0]

    # Display prediction text
    label = decoded[0][1]
    confidence = decoded[0][2]

    text = f"{label}: {confidence*100:.2f}%"
    color = (0, 255, 0)

    # Check if elephant detected
    detected = False
    for (id, name, score) in decoded:
        if name in elephant_labels and score > 0.30:
            detected = True
            break

    if detected:
        text = "🐘 ELEPHANT DETECTED!"
        color = (0, 255, 0)
        cv2.putText(frame, text, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 4)
    else:
        cv2.putText(frame, text, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    # Show webcam output
    cv2.imshow("Elephant Recognition - Live Camera", frame)

    # Exit on ESC key
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
