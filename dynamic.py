import cv2
import mediapipe as mp
import numpy as np
import math
import os 

mp_hands = mp.solutions.hands


def extract_hand_features(hand_landmarks):
    """
    Returns:
        features: 63 normalized features
        wrist: raw wrist coordinates
    """

    wrist = hand_landmarks.landmark[0]

    p5 = hand_landmarks.landmark[5]
    p17 = hand_landmarks.landmark[17]

    scale = math.sqrt(
        (p5.x - p17.x) ** 2 +
        (p5.y - p17.y) ** 2 +
        (p5.z - p17.z) ** 2
    )

    if scale < 1e-6:
        scale = 1e-6

    features = []

    for lm in hand_landmarks.landmark:

        x = (lm.x - wrist.x) / scale
        y = (lm.y - wrist.y) / scale
        z = (lm.z - wrist.z) / scale

        features.extend([x, y, z])

    return features, [wrist.x, wrist.y, wrist.z]


def create_dynamic_sequence(video_path):

    sequence = []

    prev_left_wrist = None
    prev_right_wrist = None

    cap = cv2.VideoCapture(video_path)

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            results = hands.process(rgb)

            left_features = [0.0] * 63
            right_features = [0.0] * 63

            left_wrist = [0.0, 0.0, 0.0]
            right_wrist = [0.0, 0.0, 0.0]

            if results.multi_hand_landmarks and results.multi_handedness:

                for hand_landmarks, handedness in zip(
                    results.multi_hand_landmarks,
                    results.multi_handedness
                ):

                    features, wrist = extract_hand_features(
                        hand_landmarks
                    )

                    label = handedness.classification[0].label

                    if label == "Left":
                        left_features = features
                        left_wrist = wrist
                    else:
                        right_features = features
                        right_wrist = wrist

            # -----------------------------
            # Relative wrist motion
            # -----------------------------

            if prev_left_wrist is None:
                left_motion = [0.0, 0.0, 0.0]
            else:
                left_motion = [
                    left_wrist[0] - prev_left_wrist[0],
                    left_wrist[1] - prev_left_wrist[1],
                    left_wrist[2] - prev_left_wrist[2]
                ]

            if prev_right_wrist is None:
                right_motion = [0.0, 0.0, 0.0]
            else:
                right_motion = [
                    right_wrist[0] - prev_right_wrist[0],
                    right_wrist[1] - prev_right_wrist[1],
                    right_wrist[2] - prev_right_wrist[2]
                ]

            # -----------------------------
            # Relative hand position
            # -----------------------------

            hand_relation = [
                right_wrist[0] - left_wrist[0],
                right_wrist[1] - left_wrist[1],
                right_wrist[2] - left_wrist[2]
            ]

            frame_features = (
                left_features +
                right_features +
                left_motion +
                right_motion +
                hand_relation
            )

            sequence.append(frame_features)

            prev_left_wrist = left_wrist
            prev_right_wrist = right_wrist

    cap.release()

    return np.array(sequence, dtype=np.float32)


if __name__=="__main__":
    

    video_path = "./data/raw"
    
    try:  
        if os.path.exists(video_path):
            print(f"Processing videos in {video_path}")
    except:
        print(f"Directory {video_path} not found")  
    
    files = sorted(os.listdir(video_path))
    for file in files:  
     print(f"processing got started for {file}")
     
     word = os.path.splitext(file)[0]
     sequence = create_dynamic_sequence(os.path.join(video_path, file))
     save_path="./data/ processed"
     
     if not os.path.exists(save_path):
        os.makedirs(save_path)
     
     np.save(f"{save_path}/{word}.npy", sequence)
     print(sequence.shape)
     print(sequence.shape[0], "frames captured for", word)

 