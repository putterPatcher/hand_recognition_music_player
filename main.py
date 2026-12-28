import cv2 as cv
import time
import mediapipe as mp
import numpy as np
from detect_finger import detect_finger
from play_notes import play_c, play_d, play_e, play_f, play_a, play_b

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2,
)

cap = cv.VideoCapture(0)
cap.set(3, 1200)
cap.set(4, 1080)

mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_styles = mp.tasks.vision.drawing_styles

MARGIN = 10  # pixels
FONT_SIZE = 1
FONT_THICKNESS = 1
HANDEDNESS_TEXT_COLOR = (88, 205, 54) # vibrant green

def draw_landmarks_on_image(rgb_image, detection_result):
  hand_landmarks_list = detection_result.hand_landmarks
  handedness_list = detection_result.handedness
  annotated_image = np.copy(rgb_image)

  # Loop through the detected hands to visualize.

  if len(hand_landmarks_list) == 0:
    cv.putText(annotated_image, "No hands detected", (MARGIN, MARGIN + 20), cv.FONT_HERSHEY_DUPLEX,
                FONT_SIZE, (255, 0, 0), FONT_THICKNESS, cv.LINE_AA)

  for idx in range(len(hand_landmarks_list)):
    hand_landmarks = hand_landmarks_list[idx]
    handedness = handedness_list[idx]

    # Draw the hand landmarks.
    mp_drawing.draw_landmarks(
      annotated_image,
      hand_landmarks,
      mp_hands.HAND_CONNECTIONS,
      mp_drawing_styles.get_default_hand_landmarks_style(),
      mp_drawing_styles.get_default_hand_connections_style())

    # Get the top left corner of the detected hand's bounding box.
    height, width, _ = annotated_image.shape
    x_coordinates = [landmark.x for landmark in hand_landmarks]
    y_coordinates = [landmark.y for landmark in hand_landmarks]
    text_x = int(min(x_coordinates) * width)
    text_y = int(min(y_coordinates) * height) - MARGIN

    # Draw handedness (left or right hand) on the image.
    cv.putText(annotated_image, f"{handedness[0].category_name}",
                (text_x, text_y), cv.FONT_HERSHEY_DUPLEX,
                FONT_SIZE, HANDEDNESS_TEXT_COLOR, FONT_THICKNESS, cv.LINE_AA)

  return annotated_image


def main():
    prev_time = 0
    while True:
        attempt = 0
        success, img = cap.read()
        while not success and attempt < 5:
            time.sleep(0.2)
            success, img = cap.read()
            attempt += 1
        if not success:
            print("Failed to capture image after 5 attempts.")
            break

        # Calculate FPS
        curr_time = time.perf_counter()
        fps = 1 / (curr_time - prev_time) if prev_time > 0 else 0
        prev_time = curr_time

        img = cv.cvtColor(img, cv.COLOR_BGR2RGB)

        cv.putText(
            img, 
            f"FPS: {int(fps)}", 
            (10, 500),                   # Position (x, y)
            cv.FONT_HERSHEY_SIMPLEX,   # Font
            1,                          # Font scale
            (0, 255, 0),                # Color (Green in BGR)
            2                           # Thickness
        )
        
        with HandLandmarker.create_from_options(options) as landmarker:
            # Synchronous single-image call (stateless across images)
            result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img))

            img = draw_landmarks_on_image(img, result)
            detected_fingers, img = detect_finger(result, img)
            if len(detected_fingers) > 0:
                print("Detected fingers:", detected_fingers)
                if "pinky" in detected_fingers and "ring" in detected_fingers and "middle" in detected_fingers and "index" in detected_fingers:
                    play_f()
                elif "ring" in detected_fingers and "middle" in detected_fingers and "index" in detected_fingers:
                    play_e()
                elif "middle" in detected_fingers and "index" in detected_fingers:
                    play_d()
                elif "index" in detected_fingers:
                    play_c()
                elif "middle" in detected_fingers:
                    play_a()
                elif "pinky" in detected_fingers:
                    play_b()
            cv.imshow("Image", cv.cvtColor(img, cv.COLOR_RGB2BGR))


        if cv.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv.destroyAllWindows()

if __name__ == "__main__":
    main()