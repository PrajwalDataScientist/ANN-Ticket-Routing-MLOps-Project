# ANN Ticket Routing – MLOps Project

This project implements an end-to-end MLOps pipeline for automatic customer ticket routing using NLP and Machine Learning.

## Problem
Support teams receive thousands of tickets. This system classifies them into Technical Support, Product Support, or Customer Service automatically.

## Pipeline
Data → ETL → TF-IDF → ANN / Logistic Regression → MLflow → FastAPI API

## How to Run
python etl/etl_pipeline.py
python train_ann.py
uvicorn predict:app --reload

## API
POST /predict
{
  "text": "My internet is not working"
}

## 📸 Project Output

<p align="center">
  <img src="Screenshot 2026-01-13 135426.png" width="700"/>
</p>