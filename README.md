##Overview

This project implements a real-time sentiment analysis system using a deep learning LSTM model exposed via a FastAPI REST API.

The system is designed to:
-preprocess raw text input
-run inference using a trained LSTM model
-return sentiment predictions in real time
-support containerized deployment using Docker

This project demonstrates an end-to-end ML pipeline from training to serving.

#MODEL

Architecture: LSTM (Keras / TensorFlow)
Task: Binary sentiment classification (positive / negative)
Training data: Public sentiment dataset (e.g. Sentiment140)
Output: Trained model saved as .keras

#Reproducibility

Model architecture defined in model_def.py
Preprocessing logic centralized in preprocess.py
Training pipeline fully scripted
API loads model from models/

#Key Learnings Demonstrated

Deep learning with LSTM
Text preprocessing pipelines
Model serialization & loading
FastAPI for ML inference
Dockerized deployment
Clean project structuring