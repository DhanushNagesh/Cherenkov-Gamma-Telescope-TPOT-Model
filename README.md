# MAGIC Telescope Classifier

A TPOT AutoML classifier that distinguishes gamma ray signals from background hadron noise using data from the MAGIC telescope.

## Overview
Uses genetic algorithm optimization over 5 generations to automatically find the best ML pipeline. Achieves **88% accuracy** on validation data.

## Dataset
MAGIC Gamma Telescope dataset. Features describe the shape and orientation of light flashes detected in the atmosphere.

## Requirements
pip install tpot scikit-learn pandas numpy joblib

## Usage
Run the notebook to train the model, or load the saved pipeline:
import joblib
pipeline = joblib.load('best_pipeline.joblib')
predictions = pipeline.predict(X)

## Results
| Metric | Score |
|--------|-------|
| Accuracy | 87.99% |