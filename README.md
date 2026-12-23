# AI Office Attendance & Activity Monitoring System

## Project Overview
An AI-powered computer vision project that detects people, laptops, mobile phones and chairs in office environments using YOLOv8.

The application supports image uploads, video uploads and live webcam monitoring through Streamlit.

## Technologies Used
- Python
- YOLOv8
- OpenCV
- Streamlit
- Streamlit-WebRTC
- Pandas
- NumPy
- Pillow

## Features
- Person detection
- Laptop detection
- Mobile phone detection
- Chair detection
- Object bounding boxes
- Confidence scores
- Multiple-person tracking
- Image detection
- Video detection
- Live camera monitoring
- Activity summary dashboard

## Detection Status
- PRESENT: Person detected.
- LAPTOP ACTIVITY: Laptop detected near a person.
- USING MOBILE: Mobile phone detected near a person.

**Note:** These are visual estimates, not proof of employee productivity or actual work.

## Project Structure

```text
Object_Detection/
│
├── app.py
├── detection.py
├── test_detection.py
├── requirements.txt
├── yolov8n.pt
├── test.jpg
├── models/
├── uploads/
└── outputs/
```

## Installation

Clone the repository:

```bash
git clone https://github.com/MuhammadSabeel394/AI-Office-Monitoring-System.git
```

Open the project folder:

```bash
cd AI-Office-Monitoring-System
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

## Run Detection Test

```bash
python test_detection.py
```

Place an office image named `test.jpg` in the project folder before running the test.

## Future Improvements
- Sitting and standing posture detection
- Empty chair detection
- Employee attendance tracking
- Improved activity recognition
- Attendance reports and analytics

## Author
GitHub: [MuhammadSabeel394](https://github.com/MuhammadSabeel394)

## Disclaimer
This project is developed for educational purposes. Activity classifications are estimates and should not be treated as definitive evidence of employee productivity or attendance.