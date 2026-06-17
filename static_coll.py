

import os
import math
import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands


def extract_hand_features(hand_landmarks):
    wrist = hand_landmarks.landmark[0]

    p5 = hand_landmarks.landmark[5]
    p17 = hand_landmarks.landmark[17]

    scale = math.sqrt(
        (p5.x - p17.x) ** 2 +
        (p5.y - p17.y) ** 2 +
        (p5.z - p17.z) ** 2
    )

    scale = max(scale, 1e-6)

    features = []

    for lm in hand_landmarks.landmark:
        features.extend([
            (lm.x - wrist.x) / scale,
            (lm.y - wrist.y) / scale,
            (lm.z - wrist.z) / scale
        ])

    return features


def get_static_features(frame, hands):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    left_hand = [0.0] * 63
    right_hand = [0.0] * 63

    if result.multi_hand_landmarks and result.multi_handedness:

        for hand_landmarks, handedness in zip(
            result.multi_hand_landmarks,
            result.multi_handedness
        ):

            features = extract_hand_features(hand_landmarks)

            hand_label = handedness.classification[0].label

            if hand_label == "Left":
                left_hand = features
            else:
                right_hand = features

    return np.array(
        left_hand + right_hand,
        dtype=np.float32
    )


def process_video(video_path, hands):
    samples = []

    cap = cv2.VideoCapture(video_path)

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        features = get_static_features(frame, hands)
        samples.append(features)

    cap.release()

    return np.array(samples, dtype=np.float32)


def main(input_dir, output_dir):

    os.makedirs(output_dir, exist_ok=True)

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.5
    ) as hands:

        files = sorted(os.listdir(input_dir))

        for file in files:

            if not file.lower().endswith(
                (".mp4", ".avi", ".mov", ".mkv")
            ):
                continue

            video_path = os.path.join(input_dir, file)

            if not os.path.exists(video_path):
                continue

            word = os.path.splitext(file)[0]

            print(f"\nProcessing: {word}")

            X = process_video(video_path, hands)

            if len(X) == 0:
                print("No frames extracted.")
                continue

            save_path = os.path.join(
                output_dir,
                f"{word}.npy"
            )

            np.save(save_path, X)

            print(f"Saved: {save_path}")
            print(f"Shape: {X.shape}")


if __name__ == "__main__":

    INPUT_DIR = "./data/raw/"

    OUTPUT_DIR = (
        "./dataset_landmarks/"
        "alphabets_chunks_coord/store"
    )

    main(INPUT_DIR, OUTPUT_DIR)