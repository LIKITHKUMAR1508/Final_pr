import json
import time

import cv2 as cv
import mediapipe as mp
import numpy as np
import tensorflow as tf



# --- Model compatibility patch ---
# The saved model stores 'quantization_config' on Dense layers (from a Keras
# version that supported quantization-aware training). The current Keras version
# does not understand this kwarg, so we patch Dense.__init__ to silently drop it
# before loading the model. This prevents crashes during load_model / predict.
_orig_dense_init = tf.keras.layers.Dense.__init__


def _patched_dense_init(self, *args, **kwargs):
    kwargs.pop("quantization_config", None)
    _orig_dense_init(self, *args, **kwargs)


tf.keras.layers.Dense.__init__ = _patched_dense_init

# --- Constants ---
IMG_SIZE = 224
MODEL_PATH = "models/best_asl_modelv10.keras"
CLASS_NAMES_PATH = "models/class_names.json"
HAND_MODEL_PATH = "models/hand_landmarker.task"
STABLE_FRAMES = 5  # consecutive matching predictions required to accept a letter
MAX_RETRIES = 10   # max consecutive camera-read failures before giving up
COOLDOWN_SECONDS = 1.0  # minimum time between accepting two letters

# --- Create three display windows ---
cv.namedWindow("live window", cv.WINDOW_NORMAL)
cv.namedWindow("hand window", cv.WINDOW_NORMAL)
cv.namedWindow("word window", cv.WINDOW_NORMAL)

# --- Load the trained model ---
model = tf.keras.models.load_model(MODEL_PATH)

# --- Load letter names ---
with open(CLASS_NAMES_PATH) as f:
    class_names = json.load(f)

# --- MediaPipe hand-landmarker setup ---
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarkerResult = mp.tasks.vision.HandLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode
HC = mp.tasks.vision.HandLandmarksConnections
mp_drawing = mp.tasks.vision.drawing_utils

# The old training dataset used the original MediaPipe connection (1, 5),
# but newer MediaPipe changed the numbering to (0, 5). We rebuild the palm
# connection list with (0, 5) to match the skeleton the model was trained on.
PALM = [
    HC.Connection(0, 1),
    HC.Connection(0, 5),
    HC.Connection(9, 13),
    HC.Connection(13, 17),
    HC.Connection(5, 9),
    HC.Connection(0, 17),
]
HAND_CONNECTIONS = (
    PALM
    + HC.HAND_THUMB_CONNECTIONS
    + HC.HAND_INDEX_FINGER_CONNECTIONS
    + HC.HAND_MIDDLE_FINGER_CONNECTIONS
    + HC.HAND_RING_FINGER_CONNECTIONS
    + HC.HAND_PINKY_FINGER_CONNECTIONS
)

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=HAND_MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
)

cap = cv.VideoCapture(0)
start_time = time.monotonic()

# --- Word-building state ---
word = ""
stable_counter = 0
last_predicted = None
last_accept_time = 0  # timestamp of last accepted letter (for cooldown)
retry_count = 0

with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        if not ret:
            # Camera read failed — re-open and retry (up to MAX_RETRIES)
            retry_count += 1
            print(f"Camera read failed ({retry_count}/{MAX_RETRIES})")
            if retry_count > MAX_RETRIES:
                print("Camera unavailable, exiting")
                break
            cap.release()
            cap = cv.VideoCapture(0)
            key = cv.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            continue
        retry_count = 0

        h, w, c = frame.shape
        white_img_rgb = np.full((h, w, c), 255, np.uint8)

        rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        frame_timestamp_ms = int((time.monotonic() - start_time) * 1000)

        try:
            result: HandLandmarkerResult = landmarker.detect_for_video(mp_image, frame_timestamp_ms)
        except Exception as e:
            print(f"MediaPipe detection error: {e}")
            result = None

        label_text = "No hand detected"
        predicted_label = None
        confidence_score = 0.0

        if result and result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                mp_drawing.draw_landmarks(
                    white_img_rgb,
                    hand_landmarks,
                    HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec((0, 255, 0), 6),
                    mp_drawing.DrawingSpec((255, 0, 0), 4),
                )

            try:
                resized_rgb = cv.resize(white_img_rgb, (IMG_SIZE, IMG_SIZE))
                input_frame = np.expand_dims(resized_rgb.astype(np.uint8), axis=0)

                predictions = model.predict(input_frame, verbose=0)
                probabilities = predictions[0]
                predicted_class_index = np.argmax(probabilities)
                confidence_score = probabilities[predicted_class_index]
                predicted_label = class_names[predicted_class_index]

                label_text = f"{predicted_label} ({confidence_score * 100:.1f}%)"
            except Exception as e:
                print(f"Model prediction error: {e}")
                predicted_label = None
                label_text = "Prediction error"

            # --- Stability check: accept a letter only after STABLE_FRAMES
            # consecutive matching predictions ---
            if predicted_label is not None and predicted_label == last_predicted:
                stable_counter += 1
            else:
                stable_counter = 0
            last_predicted = predicted_label

            if stable_counter >= STABLE_FRAMES:
                current_time = time.monotonic()
                if current_time - last_accept_time >= COOLDOWN_SECONDS:
                    word += predicted_label
                    last_accept_time = current_time
                    stable_counter = 0
                else:
                    stable_counter = 0  # still reset; user must show the new letter again
        else:
            stable_counter = 0
            last_predicted = None

        white_img_bgr = cv.cvtColor(white_img_rgb, cv.COLOR_RGB2BGR)

        # --- Draw label on live frame ---
        cv.putText(frame, label_text, (20, 40), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # --- Draw word bar at bottom of live frame ---
        cv.rectangle(frame, (0, h - 60), (w, h), (0, 0, 0), -1)
        cv.putText(frame, word, (20, h - 20), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # --- Show all three windows ---
        cv.imshow("live window", frame)
        cv.imshow("hand window", white_img_bgr)

        # Word window: a clean white canvas showing the current word
        word_canvas = np.full((200, max(w, 800), 3), 255, np.uint8)
        cv.putText(word_canvas, word, (20, 120), cv.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)
        cv.imshow("word window", word_canvas)

        # --- Position the windows so all three are visible ---
        cv.moveWindow("live window", 0, 0)
        cv.moveWindow("hand window", w + 10, 0)
        cv.moveWindow("word window", 0, h + 40)

        # --- Keyboard controls ---
        key = cv.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            word = ""
        elif key == ord(" "):
            word += " "

cap.release()
cv.destroyAllWindows()
