<div align="center">

# Vehicle-and-Pedistrian-detection

**Real-time vehicle and pedestrian detection for Bangladeshi road environments and general traffic footage using Python, OpenCV, and Haar/LBP Cascade Classifiers.**

[![Language](https://img.shields.io/badge/Language-Python%203-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.6.0-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Algorithm](https://img.shields.io/badge/Algorithm-Haar%20%26%20LBP%20Cascades-008080?style=for-the-badge)](https://docs.opencv.org/4.x/db/d28/tutorial_cascade_classifier.html)
[![Dataset](https://img.shields.io/badge/Dataset-Poribohon--BD-orange?style=for-the-badge)](https://data.mendeley.com/datasets/pwyyg8zmk5/2)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Datasets](#datasets-)
- [Method](#method-)
- [Classifier](#classifier-)
- [Training](#training-)
- [Project Structure](#project-structure)
- [Getting Started & Commands](#getting-started--commands)
- [Roadmap](#roadmap)

---

## Overview

This application is able to detect and track vehicles and pedestrians on camera for autonomous cars and/or in cases of provided video files using open computer vision. The different Vehicles that this application is able to detect are Cars, Buses, CNGs (a prominent vehicle in Bangladesh), Bikes and Two-wheelers, and finally pedestrians of course. The underlying algorithm used in order to create the classifier is the “Haar cascade algorithm”. We select OpenCV as the development tool for the implementation of vehicles and pedestrian detection in a video segment. This application is developed in Python using OpenCV 4.6.0

---

## Datasets :

Around 1000+ Bangladeshi local vehicle image datasets were used to train the cascade classifier.

- The dataset is available at: https://data.mendeley.com/datasets/pwyyg8zmk5/2
- Corresponding Research paper of the dataset: https://www.researchgate.net/publication/347763603_Poribohon-BD_Bangladeshi_local_vehicle_image_dataset_with_annotation_for_classification

**Demo dataset is present in this repository**

### Demo Dataset Breakdown (`datasets/`)

The repository includes **831 sample images** (`342` positive and `489` negative samples) organized for cascade training and experimentation:

| Class Directory | Positive Samples (`p/`) | Negative Samples (`n/`) | Total Images |
| :--- | :---: | :---: | :---: |
| `datasets/bus_/` | 54 | 18 | 72 |
| `datasets/cng./` | 216 | 408 | 624 |
| `datasets/pedistrian_/` | 36 | 36 | 72 |
| `datasets/two-wheelers_/` | 36 | 27 | 63 |
| **Total** | **342** | **489** | **831** |

---

## Method :

We used the Haar cascade classifier to classify the different vehicles. Our methods are listed below.

But first, We divided the objects into six classes: **Bus**, **Car**, **Two-wheelers**, **CNG**, **Rickshaw**, and **Pedestrian** *(with five active detector modules implemented in `main/` and Rickshaw included in the target taxonomy)*.

### Step 1: Collection of Positive and Negative Image Set
Positive images containing the target object class (e.g., buses, CNGs, two-wheelers, cars, pedestrians) and negative background images without the target object (stored in `p/` and `n/` folders under `datasets/`) are curated from the **Poribohon-BD** dataset and supporting background imagery. Positive samples are cropped or annotated with bounding coordinates into a positive descriptor list, while negative images are indexed in a background description file (`bg.txt`).

### Step 2: Training the Haar cascade Classifier on the negative and the positive dataset
A multi-stage **Gentle AdaBoost (`GAB`)** boosted cascade is trained over the positive and negative sample sets using OpenCV's cascade training pipeline. Across **20 boosted stages**, weak classifiers evaluate **Haar-like features** (edge, line, and center-surround intensity differences computed rapidly via integral images) or **LBP (Local Binary Patterns)** features, rejecting background regions early while passing candidate regions forward (`minHitRate` of `0.995`–`0.999` and `maxFalseAlarm` of `0.5` per stage).

### Step 3: Generating the trained XML file.
Once training converges across all cascade stages, OpenCV serializes the boosted stage thresholds, weak-tree weights, feature coordinates, and detection window dimensions into standalone XML cascade files (`Bus_front.xml`, `cng.xml`, `two_wheeler.xml`, `cars.xml`, and `pedestrian.xml`).

### Step 4: Video Frame Preprocessing & Multi-Scale Detection
During inference, each Python detector opens the target video stream via `cv2.VideoCapture`, reads frames sequentially, and converts each BGR frame to single-channel grayscale using `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)`. The loaded `cv2.CascadeClassifier` then scans an image pyramid via `detectMultiScale(gray, scaleFactor, minNeighbors)` to locate target objects across multiple distances and sizes.

### Step 5: Using the Bounding box to annotate the specified vehicle and pedestrian from the video.
For every `(x, y, w, h)` detection returned by `detectMultiScale`, the script overlays a colored rectangular bounding box onto the original frame using `cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness)` and renders the live annotated output via `cv2.imshow('video', img)`. Playback continues at ~30 FPS (`cv2.waitKey(33)`) until the video ends or the user presses `Esc` (`27`).

---

## Classifier :

Each detection module in `main/` pairs a pre-trained OpenCV XML cascade with a dedicated Python inference script and sample video footage:

| Module | Python Script(s) | Cascade XML | Feature & Window | Stages / Boost | `detectMultiScale` Params | Box Color (BGR) | Sample Video(s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Bike / Two-Wheeler** | `detection_two_wheeler_1.py` | `two_wheeler.xml` | `HAAR` (`ALL`), `35×70` | 20 stages (`GAB`, `minHitRate: 0.999`) | `scaleFactor=1.01`, `minNeighbors=1` | `(0, 255, 215)` | `two_wheeler2.mp4` |
| **Bus** | `detection_bus.py` | `Bus_front.xml` | `LBP`, `30×30` | 20 stages (`GAB`, `minHitRate: 0.995`) | `scaleFactor=1.16`, `minNeighbors=1` | `(0, 0, 255)` | `bus1.mp4`, `bus.mp4` |
| **Car** | `detection_car_1.py`, `detection_car_2.py` | `cars.xml` | `HAAR` (`cars3`), `20×20` | OpenCV Haar Cascade | `scaleFactor=1.1`, `minNeighbors=2` | `(0, 255, 255)` | `video.avi`, `video1.avi` |
| **CNG (Auto-Rickshaw)** | `detection_cng.py` | `cng.xml` | `HAAR` (`BASIC`), `32×32` | 20 stages (`GAB`, `minHitRate: 0.995`) | `scaleFactor=1.1`, `minNeighbors=2` | `(0, 255, 255)` | `cng.mp4`, `cng.avi` |
| **Pedestrian** | `detection_pedestrian.py` | `pedestrian.xml` | `HAAR` (Full-body), `14×28` | ETH Zurich Cascade | `scaleFactor=1.3`, `minNeighbors=2` | `(0, 255, 210)` | `pedestrians.avi` |

---

## Training :

The custom cascades (`two_wheeler.xml`, `cng.xml`, and `Bus_front.xml`) were trained using OpenCV's classic cascade training utilities (`opencv_createsamples` and `opencv_traincascade`, available in OpenCV 3.x tools).

### Cascade Training Workflow

1. **Generate Positive Vector File (`.vec`)**:
   Prepare `positives.info` listing positive image paths and object bounding boxes (`path num_objects x y w h`), plus `bg.txt` listing negative background image paths, then pack positive samples into a `.vec` file:
   ```bash
   # Example for CNG (32x32 window)
   opencv_createsamples -info positives.info -bg bg.txt -vec positives.vec -w 32 -h 32 -num 216
   ```

2. **Train the Boosted Cascade (`GAB`, 20 Stages)**:
   Run `opencv_traincascade` matching the parameters recorded in the project's trained XML headers (`-bt GAB`, `-numStages 20`, `-minHitRate 0.995`, `-maxFalseAlarmRate 0.5`):
   ```bash
   # Train a HAAR cascade (e.g., CNG at 32x32; use -w 35 -h 70 -mode ALL for Two-Wheelers)
   opencv_traincascade \
     -data classifier_output/ \
     -vec positives.vec \
     -bg bg.txt \
     -numPos 180 \
     -numNeg 408 \
     -numStages 20 \
     -w 32 \
     -h 32 \
     -featureType HAAR \
     -bt GAB \
     -minHitRate 0.995 \
     -maxFalseAlarmRate 0.5 \
     -weightTrimRate 0.95 \
     -maxDepth 1 \
     -maxWeakCount 100
   ```
   > For faster training on front-view buses (`Bus_front.xml`), switch `-featureType HAAR` to `-featureType LBP` with `-w 30 -h 30`.

3. **Export Classifier**:
   Once all 20 stages complete, `classifier_output/cascade.xml` is generated and copied into the corresponding module folder under `main/`.

---

## Project Structure

```text
Vehicle-and-Pedistrian-detection/
├── datasets/
│   ├── bus_/                  # Demo bus images (54 positive, 18 negative)
│   ├── cng./                  # Demo CNG images (216 positive, 408 negative)
│   ├── pedistrian_/           # Demo pedestrian images (36 positive, 36 negative)
│   └── two-wheelers_/         # Demo two-wheeler images (36 positive, 27 negative)
├── main/
│   ├── Bike Detection/
│   │   ├── detection_two_wheeler_1.py
│   │   ├── two_wheeler.xml
│   │   └── two_wheeler2.mp4
│   ├── Bus Detection/
│   │   ├── detection_bus.py
│   │   ├── Bus_front.xml
│   │   ├── bus.mp4
│   │   └── bus1.mp4
│   ├── Car Detection/
│   │   ├── detection_car_1.py
│   │   ├── detection_car_2.py
│   │   ├── cars.xml
│   │   ├── video.avi
│   │   └── video1.avi
│   ├── CNG Detection/
│   │   ├── detection_cng.py
│   │   ├── cng.xml
│   │   ├── cng.avi
│   │   └── cng.mp4
│   └── Pedestrian Detection/
│       ├── detection_pedestrian.py
│       ├── pedestrian.xml
│       └── pedestrians.avi
└── README.md
```

---

## Getting Started & Commands

### Prerequisites
- **Python**: Python 3.7+
- **OpenCV**: `opencv-python` (originally developed with **OpenCV 4.6.0**)
- A desktop display environment (X11/Wayland/macOS/Windows) for `cv2.imshow` window rendering.

### 1. Clone & Set Up Environment

```bash
git clone https://github.com/HaaaSiiiib/Vehicle-and-Pedistrian-detection.git
cd Vehicle-and-Pedistrian-detection

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install OpenCV
pip install opencv-python==4.6.0.66
```

### 2. Run Individual Detectors

> **Note:** Each script loads its `.xml` cascade and video file using relative paths, so run it from inside its respective folder. Press **`Esc`** at any time to close the video window.

```bash
# 1. Two-Wheeler / Bike Detection
cd "main/Bike Detection" && python3 detection_two_wheeler_1.py

# 2. Bus Detection
cd "main/Bus Detection" && python3 detection_bus.py

# 3. Car Detection (video.avi or video1.avi)
cd "main/Car Detection" && python3 detection_car_1.py
cd "main/Car Detection" && python3 detection_car_2.py

# 4. CNG Detection
cd "main/CNG Detection" && python3 detection_cng.py

# 5. Pedestrian Detection
cd "main/Pedestrian Detection" && python3 detection_pedestrian.py
```

### 3. Run on a Custom Video or Live Webcam

To test a cascade on a live camera feed (`0`) instead of a bundled sample video, update `video_src = 0` (or point `video_src` to your video file path) in the corresponding script and run it again.

---

## Roadmap

- [ ] **Rickshaw Detector Module**: Complete training and integration of the 6th planned class (`Rickshaw`) from the Poribohon-BD dataset.
- [ ] **Unified Multi-Class Runner**: Combine all 5+ XML cascades into a single CLI script supporting `--source` (video file or webcam index), class-labeled bounding boxes, and FPS metrics.
- [ ] **Non-Maximum Suppression & Deep Learning Upgrade**: Add detection filtering and benchmark modern real-time object detectors (e.g., YOLOv8 / MobileNet-SSD) against the Haar/LBP baseline for occluded traffic scenes.
