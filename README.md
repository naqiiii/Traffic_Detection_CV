# CV (Detection) Traffic Monitoring System

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green.svg)](https://opencv.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange.svg)](https://github.com/ultralytics/ultralytics)
[![DeepSORT](https://img.shields.io/badge/DeepSORT-Tracking-red.svg)](https://github.com/nwojke/deep_sort)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A real-time computer vision-based traffic monitoring system that detects, tracks, and analyzes vehicle movement using YOLOv8 object detection and DeepSORT tracking algorithms.

![Traffic Monitoring Demo](demo.gif)

## Features

- **Real-time Vehicle Detection** - Detects cars, motorcycles, buses, and trucks using YOLOv8
- **Multi-Object Tracking** - DeepSORT algorithm for robust vehicle tracking across frames
- **Speed Estimation** - Calculates vehicle speed in km/h
- **Traffic Violation Detection** - Identifies speeding vehicles and wrong-way driving
- **Lane-wise Analysis** - Multi-lane traffic counting and statistics
- **Traffic Density Classification** - Real-time classification (Light/Moderate/Heavy)
- **Automated Logging** - CSV export with timestamps, vehicle types, speeds, and events
- **Violation Capture** - Automatic screenshot capture of violations
- **Interactive HUD** - Real-time statistics overlay with live indicators

## Table of Contents

- [Demo](#-demo)
- [Installation](#-installation)
- [Usage](#-usage)
- [Configuration](#-configuration)
- [Project Structure](#-project-structure)
- [How It Works](#-how-it-works)
- [Output Files](#-output-files)
- [Customization](#-customization)
- [Troubleshooting](#-troubleshooting)
- [Future Improvements](#-future-improvements)
- [Contributing](#-contributing)
- [License](#-license)
- [Acknowledgments](#-acknowledgments)

## Demo

### System Output
```
Total Crossed: 142
Active Vehicles: 8
Violations: 23
Lane 1: 45 | Lane 2: 52 | Lane 3: 45
Traffic Density: Moderate
```

### Features Showcase
| Feature | Description |
|---------|-------------|
| ![Detection](assets/detection.png) | Multi-vehicle detection with bounding boxes |
| ![Tracking](assets/tracking.png) | Persistent ID tracking across frames |
| ![Speed](assets/speed.png) | Real-time speed estimation |
| ![Violations](assets/violation.png) | Automatic violation detection |

## Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-capable GPU (optional, for faster processing)
- Webcam or video file

### Step 1: Clone the Repository
```bash
git clone https://github.com/yourusername/traffic-monitoring-system.git
cd traffic-monitoring-system
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Download YOLOv8 Model
The YOLOv8 nano model will be downloaded automatically on first run, or you can manually download:
```bash
# The script will auto-download yolov8n.pt
# Or manually: wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt
```

## Usage

### Basic Usage
```bash
python main.py
```

### Run with Custom Video
```bash
# Replace 'video.mp4' in main.py with your video path
# Or modify the code:
cap = cv2.VideoCapture("your_video.mp4")
```

### Run with Webcam
```python
# In main.py, change:
cap = cv2.VideoCapture(0)  # 0 for default webcam
```

### Controls
- **ESC** - Exit the application
- **P** - Pause/Resume video

## ⚙️ Configuration

Edit the `CONFIG` dictionary in `main.py`:

```python
CONFIG = {
    'line_y_ratio': 0.5,        # Detection line position (0.0-1.0)
    'cross_buffer': 8,          # Crossing detection buffer zone (pixels)
    'max_history': 40,          # Position history for speed calculation
    'pixels_per_meter': 10,     # Calibration factor (adjust for your video)
    'speed_limit': 60,          # Speed limit in km/h
    'skip_frames': 1,           # Process every Nth frame (higher = faster)
    'resize_width': 640,        # Resize width for processing
    'lanes_split': 3,           # Number of lanes to monitor
}
```

### Calibrating Speed Measurement

1. Measure a known distance in your video (e.g., lane width = 3.5 meters)
2. Count pixels for that distance (e.g., 35 pixels)
3. Calculate: `pixels_per_meter = 35 / 3.5 = 10`
4. Update in CONFIG

## How It Works

### 1. **Detection Phase**
- YOLOv8 detects vehicles in each frame
- Filters detections by class (car, motorcycle, bus, truck)
- Applies size and aspect ratio validation to reduce false positives

### 2. **Tracking Phase**
- DeepSORT assigns unique IDs to detected vehicles
- Maintains ID consistency across frames
- Handles occlusions and re-identification

### 3. **Analysis Phase**
- Monitors vehicle crossing over detection line
- Calculates speed using position history
- Detects violations (speeding, wrong direction)
- Classifies lane occupancy

### 4. **Logging & Output**
- Records events in CSV format
- Captures violation screenshots
- Generates annotated output video
- Displays real-time statistics

### Architecture Diagram
```
Input Video → YOLOv8 Detection → DeepSORT Tracking → 
Analysis (Speed, Lane, Crossing) → Violation Detection → 
Output (Video, Logs, Screenshots)
```

## Output Files

### 1. `output.mp4`
Annotated video with:
- Bounding boxes around vehicles
- Vehicle IDs and labels
- Speed indicators
- HUD with statistics
- Detection line visualization

### 2. `traffic_log.csv`
CSV format:
```csv
timestamp,track_id,label,speed_kmh,event,lane
2024-01-15 14:30:52,12,car,45.3,CROSS,Lane 2
2024-01-15 14:30:58,8,bus,38.7,CROSS,Lane 1
```

### 3. `violations/` Directory
Individual vehicle images captured during violations, named:
```
{vehicle_type}_{track_id}_{timestamp}.jpg
```

## Customization

### Change Detection Line Position
```python
CONFIG['line_y_ratio'] = 0.6  # Move line to 60% from top
```

### Adjust Detection Confidence
In `detector.py`:
```python
results = model(frame, conf=0.7)  # Increase from 0.6 for fewer detections
```

### Modify Color Scheme
```python
CONFIG['colors']['car'] = (0, 255, 0)  # Change car color to green
```

### Add New Vehicle Types
In `detector.py`:
```python
VEHICLE_CLASSES = {
    2: 'car',
    3: 'motorcycle',
    5: 'bus',
    7: 'truck',
    1: 'bicycle'  # Add bicycle detection
}
```

### Change Number of Lanes
```python
CONFIG['lanes_split'] = 4  # Monitor 4 lanes instead of 3
```
## Future Improvements

- [ ] Real-time streaming support (RTSP)
- [ ] Multiple camera support
- [ ] Vehicle classification by color
- [ ] License plate recognition
- [ ] Database integration (MongoDB/PostgreSQL)
- [ ] Web dashboard for analytics
- [ ] Mobile app integration
- [ ] Cloud deployment (AWS/Azure)
- [ ] Advanced analytics (peak hours, patterns)
- [ ] Email/SMS alerts for violations

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Contribution Guidelines
- Follow PEP 8 style guide
- Add comments for complex logic
- Update README if adding new features
- Test thoroughly before submitting

## 🙏 Acknowledgments

- **YOLOv8** by [Ultralytics](https://github.com/ultralytics/ultralytics)
- **DeepSORT** by [Nicolai Wojke](https://github.com/nwojke/deep_sort)
- **OpenCV** community
- Inspired by smart city traffic management systems

## 📧 Contact

**Syed Hassan Raza**
- GitHub: [@naqiiii](https://github.com/yourusername)
- Email: hassanraza01052@gmail.com 
- LinkedIn: https://www.linkedin.com/in/syed-hassan-raza1052/

---

<div align="center">

**If you find this project useful, please consider giving it a ⭐!**

Made with ❤️ by Syed Hassan Raza

</div>
