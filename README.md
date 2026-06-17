# Sign Language Landmark Dataset

## Overview

This dataset contains hand landmark coordinates extracted from sign language videos using MediaPipe Hands. The dataset is designed for training and evaluating machine learning models for sign language recognition and translation.

The dataset supports both:

* **Static Sign Recognition** (Alphabet Signs, Number Signs, Static Gestures)
* **Dynamic Sign Recognition** (Words, Phrases, Motion-Based Gestures)

To improve robustness across different users and recording conditions, landmarks are processed using:

* Wrist Normalization
* Scale Normalization
* Relative Wrist Motion (Dynamic Dataset)
* Relative Hand Position Features (Dynamic Dataset)

---

## Contents

The dataset includes:

* English Alphabet Signs (A–Z)
* Common Word Signs
* Static Sign Samples
* Dynamic Sign Sequences
* Landmark coordinates stored as NumPy arrays (`.npy`)
* Hand skeleton data consisting of 21 landmarks per hand
* Left and Right hand landmark features

---

# Landmark Representation

MediaPipe Hands detects:

* 21 hand landmarks
* 3 coordinates per landmark (`x`, `y`, `z`)

Each hand contains:

```text
21 × 3 = 63 Features
```

Both hands contain:

```text
63 + 63 = 126 Features
```

Missing hands are represented using zero-filled vectors to maintain a consistent feature size.

---

# Preprocessing Pipeline

## Static Signs

```text
Video
 ↓
Frame Sampling
 ↓
MediaPipe Hands
 ↓
Wrist Normalization
 ↓
Scale Normalization
 ↓
Flatten
 ↓
126 Features
 ↓
Save Dataset
```

### Wrist Normalization

Each landmark is translated relative to its wrist:

```python
x = landmark_x - wrist_x
y = landmark_y - wrist_y
z = landmark_z - wrist_z
```

This removes dependence on hand position within the image.

### Scale Normalization

Hand size is normalized using the distance between:

```text
Landmark 5  (Index MCP)
Landmark 17 (Pinky MCP)
```

```python
scale = distance(landmark_5, landmark_17)
```

```python
x = x / scale
y = y / scale
z = z / scale
```

This reduces the effect of different hand sizes and camera distances.

---

# Static Dataset Format

Each sample contains:

```text
126 Features
```

Shape:

```python
(126,)
```

Example:

```python
[
    left_hand_features(63),
    right_hand_features(63)
]
```

Dataset Shape:

```python
(samples, 126)
```

Example:

```python
(5000, 126)
```

---

# Dynamic Signs

Dynamic signs contain movement information and are stored as sequences.

## Dynamic Pipeline

```text
Video
 ↓
MediaPipe Hands
 ↓
Wrist Normalization
 ↓
Scale Normalization
 ↓
Flatten
 ↓
Relative Wrist Motion
 ↓
Relative Hand Position
 ↓
Frame Feature Vector
 ↓
Sequence Creation
 ↓
Save .npy File
```

---

## Relative Wrist Motion

Motion is calculated between consecutive frames:

```python
dx = current_wrist_x - previous_wrist_x
dy = current_wrist_y - previous_wrist_y
dz = current_wrist_z - previous_wrist_z
```

Features:

```text
Left Wrist Motion  = 3
Right Wrist Motion = 3
```

Total:

```text
6 Features
```

---

## Relative Hand Position

Relationship between both wrists:

```python
dx = right_wrist_x - left_wrist_x
dy = right_wrist_y - left_wrist_y
dz = right_wrist_z - left_wrist_z
```

Features:

```text
3 Features
```

---

## Dynamic Frame Representation

Each frame contains:

```text
126 Landmark Features
+ 6 Wrist Motion Features
+ 3 Relative Hand Position Features
-----------------------------------
135 Features
```

Frame Shape:

```python
(135,)
```

---

## Dynamic Sequence Format

Example:

```python
sequence.shape
```

Output:

```python
(30, 135)
```

Meaning:

* 30 frames per sequence
* 135 features per frame

---

## Directory Structure

```text
dataset/
│
├── static/
│   ├── A/
│   ├── B/
│   ├── C/
│   └── ...
│
└── dynamic/
    ├── hello/
    │   ├── hello_1.npy
    │   ├── hello_2.npy
    │   └── hello_3.npy
    │
    ├── bye/
    └── thanks/
```

---

## Example Dynamic Sample

```python
hello_1.npy
```

Shape:

```python
(30, 135)
```

Meaning:

```text
30 Frames
135 Features Per Frame
```

---

## Applications

This dataset can be used for:

* Sign Language Recognition
* Gesture Classification
* Human-Computer Interaction
* Sequence Modeling
* Computer Vision Research
* Deep Learning Applications

---

## Recommended Models

### Static Signs

* Random Forest
* SVM
* XGBoost
* MLP

Input Shape:

```python
(126,)
```

### Dynamic Signs

* LSTM
* GRU
* Transformer

Input Shape:

```python
(frames, 135)
```

Example:

```python
(30, 135)
```
