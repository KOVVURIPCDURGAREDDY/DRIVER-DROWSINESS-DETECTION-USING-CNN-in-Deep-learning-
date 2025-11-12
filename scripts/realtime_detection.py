import cv2
import numpy as np
import tensorflow as tf
import pygame
import os
from collections import deque

# ===============================
# 🔧 Configuration
# ===============================
MODEL_PATH = r"C:\Users\durga\OneDrive\Desktop\Cu university\Sem 3\Driver_Drowsiness_Detection\scripts\models\drowsiness_model_eyes.keras"
ALERT_SOUND_PATH = r"C:\Users\durga\OneDrive\Desktop\Cu university\Sem 3\Driver_Drowsiness_Detection\alert.wav"

# ===============================
# 🧠 Load Model
# ===============================
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ Model not found at {MODEL_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)

# ===============================
# 🎵 Initialize Sound
# ===============================
pygame.mixer.init()
try:
    alert_sound = pygame.mixer.Sound(ALERT_SOUND_PATH)
    alert_sound.set_volume(1.0)  # 🔊 Maximum volume
except Exception as e:
    alert_sound = None
    print(f"⚠️ Warning: Could not load alert sound: {e}")

# ===============================
# 👁️ Eye Detection
# ===============================
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

# ===============================
# 🎥 Webcam Setup
# ===============================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("❌ Cannot access webcam.")

print("🚗 Driver Drowsiness Detection Started — Press 'q' to quit.")

# ===============================
# ⚙️ Variables
# ===============================
classes = ["Closed", "Open"]
pred_history = deque(maxlen=7)  # shorter smoothing
closed_counter = 0
alert_active = False

# ===============================
# 🔄 Main Loop
# ===============================
while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Frame not captured. Exiting.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    eyes = eye_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    if len(eyes) == 0:
        cv2.putText(frame, "No eyes detected!", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    else:
        for (x, y, w, h) in eyes:
            eye = frame[y:y+h, x:x+w]
            eye = cv2.resize(eye, (64, 64))
            eye = cv2.cvtColor(eye, cv2.COLOR_BGR2RGB)

            # ✨ Light correction
            eye = cv2.convertScaleAbs(eye, alpha=1.3, beta=35)
            eye = eye.astype("float32") / 255.0
            eye = np.expand_dims(eye, axis=0)

            pred = model.predict(eye, verbose=0)[0]
            closed_prob, open_prob = pred

            label = 1 if open_prob > 0.6 else 0
            pred_history.append(label)
            smoothed_label = int(round(sum(pred_history) / len(pred_history)))

            text = f"{classes[smoothed_label]} ({open_prob:.2f} open)"
            color = (0, 255, 0) if smoothed_label == 1 else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, text, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            print(f"Raw: {pred} → {classes[smoothed_label]}")

            # ===============================
            # 🔔 Faster Alarm Logic
            # ===============================
            if smoothed_label == 0:  # Closed eyes
                closed_counter += 1
            else:
                closed_counter = max(0, closed_counter - 2)  # faster reset when open

            # Trigger alarm quickly (after ~3 closed frames)
            if closed_counter >= 3:
                if alert_sound and not alert_active:
                    alert_sound.play(loops=-1)
                    print("🚨 ALERT! Eyes closed — alarm triggered!")
                    alert_active = True

            # Stop alarm after consistent open eyes
            elif closed_counter == 0 and alert_active:
                if alert_sound and pygame.mixer.get_busy():
                    alert_sound.stop()
                    print("✅ Eyes open — alarm stopped.")
                alert_active = False

    # ===============================
    # 🖼️ Display Frame
    # ===============================
    cv2.imshow("Driver Drowsiness Detection", frame)

    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("🛑 Exiting safely...")
        break

# ===============================
# ✅ Cleanup
# ===============================
cap.release()
cv2.destroyAllWindows()
if alert_sound:
    alert_sound.stop()
pygame.mixer.quit()
print("✅ All resources released. Program closed cleanly.")
