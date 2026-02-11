🧠 Behavior Anomaly Detection using OpenCV

A real-time attention monitoring system built using OpenCV that detects faces and eyes from a webcam feed and identifies possible distraction or anomaly based on eye visibility.

🚀 Project Overview

This project uses Haar Cascade classifiers to:

Detect faces in real-time

Detect eyes inside the detected face

Monitor eye absence across frames

Classify user state as:

✅ ATTENTIVE

⚠️ POSSIBLE DISTRACTION

🚨 ANOMALY DETECTED

If eyes are not detected continuously for more than a defined threshold, the system flags it as an anomaly.

🎯 Features

Real-time webcam processing

Face detection using Haar Cascade

Eye detection inside face region

Frame-based anomaly logic

Live status display on screen

Mirror view camera feed

🛠️ Technologies Used

Python

OpenCV

Haar Cascade Classifiers

Computer Vision
