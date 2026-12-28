import numpy as np
import cv2 as cv

def detect_finger(detection_result, img) -> tuple[list[str], np.ndarray]:
    hand_landmarks_list = detection_result.hand_landmarks
    if len(hand_landmarks_list) == 0:
        return [], img

    # Assuming we are only interested in the first detected hand
    hand_landmarks = hand_landmarks_list[0]

    # Calculate if finger open or closed based on the distance between the tip and base of the finger
    open_fingers = []

    if get_distance(hand_landmarks[8]) < get_distance(hand_landmarks[6]):
        open_fingers.append("index")

    if get_distance(hand_landmarks[12]) < get_distance(hand_landmarks[10]):
        open_fingers.append("middle")

    if get_distance(hand_landmarks[16]) < get_distance(hand_landmarks[14]):
        open_fingers.append("ring")

    if get_distance(hand_landmarks[20]) < get_distance(hand_landmarks[18]):
        open_fingers.append("pinky")

    # if get_distance(hand_landmarks[4]) > get_distance(hand_landmarks[2]):
    #     open_fingers.append("thumb")

    MARGIN = 10  # pixels
    FONT_SIZE = 1
    FONT_THICKNESS = 1

    cv.putText(img, str(open_fingers), (MARGIN, MARGIN + 20), cv.FONT_HERSHEY_DUPLEX,
                FONT_SIZE, (0, 0, 255), FONT_THICKNESS, cv.LINE_AA)

    return open_fingers, img

def get_distance(point):
    # Calculate the distance from the origin (0, 0) to the given point
    return np.sqrt(point.x ** 2 + point.y ** 2)
