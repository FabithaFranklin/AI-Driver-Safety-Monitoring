# AI-Based Driver Safety Monitoring System Using Computer Vision

A real-time driver safety monitoring application that uses computer vision and deep learning to identify signs of driver fatigue, distraction, and unsafe driving behaviour.

## Overview

The system monitors driver behaviour through a webcam and analyses facial landmarks and surrounding visual information to identify potentially unsafe conditions.

It combines MediaPipe Face Mesh and YOLOv8n to monitor eye closure, yawning, head movement, and mobile phone usage. A real-time dashboard displays the driver's attention status and provides audio alerts when unsafe behaviour is detected.

## Key Features

- **Drowsiness Detection:** Monitors prolonged eye closure using Eye Aspect Ratio (EAR).
- **Yawning Detection:** Identifies yawning using Mouth Aspect Ratio (MAR).
- **Head Movement Monitoring:** Detects prolonged head turns and downward head movements.
- **Mobile Phone Detection:** Uses YOLOv8n to detect mobile phone usage.
- **Driver Attention Score:** Displays an attention score based on detected driving behaviours.
- **Real-Time Dashboard:** Displays driver monitoring results and safety status.
- **Audio Alerts:** Generates warning sounds when unsafe conditions are detected.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application development |
| OpenCV | Video capture and image processing |
| MediaPipe Face Mesh | Facial landmark detection |
| YOLOv8n | Mobile phone detection |
| NumPy | Numerical computations |

## System Workflow

1. Capture live video using the webcam.
2. Detect facial landmarks using MediaPipe Face Mesh.
3. Calculate EAR to monitor eye closure.
4. Calculate MAR to identify yawning.
5. Analyse head movements to detect distraction.
6. Detect mobile phone usage using YOLOv8n.
7. Update the driver attention score and safety status.
8. Display monitoring results on the dashboard and generate audio alerts when required.

## Project Structure

```text
AI-Driver-Safety-Monitoring/
│
├── main.py
├── yolov8n.pt
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### Prerequisites

- Python 3.12
- Webcam
- Windows operating system

### 1. Clone the Repository

```bash
git clone https://github.com/FabithaFranklin/AI-Driver-Safety-Monitoring.git
```

### 2. Navigate to the Project Directory

```bash
cd AI-Driver-Safety-Monitoring
```

### 3. Install Dependencies

```bash
py -3.12 -m pip install -r requirements.txt
```

### 4. Run the Application

```bash
py -3.12 main.py
```

Make sure the webcam is connected and accessible before starting the application.

## Model

The project uses YOLOv8n (`yolov8n.pt`) for mobile phone detection. The model weights are included in this repository.

## Future Enhancements

- Integration with vehicle systems for real-time safety assistance.
- Improved driver behaviour analysis.
- Enhanced monitoring under different lighting conditions.
- Additional distraction detection capabilities.

## Disclaimer

This project is developed for academic and educational purposes. It is a prototype driver monitoring system and is not a replacement for certified vehicle safety systems.

---

**Developed as an academic project using Artificial Intelligence, Computer Vision, and Deep Learning.**
