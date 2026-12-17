
# Indoor Object Detection

## Overview

This component identifies important indoor objects to support visually impaired users as part of the AI-Powered Smart Glasses project.

## Object Classes

The dataset contains six object classes:

| Class ID | Class |
|---|---|
| 0 | Chair |
| 1 | Table |
| 2 | Door |
| 3 | Stairs |
| 4 | Person |
| 5 | Sofa |

## Dataset Information

- Total images: 3,828
- Total annotations: 12,816
- Number of classes: 6
- Annotation format: YOLO

The dataset combines five prepared YOLO-format datasets.

The complete dataset is stored separately in Google Drive.

## Models

Two approaches will be investigated:

1. Custom lightweight CNN
2. Fine-tuned YOLO-nano

The models will be evaluated and compared using the same dataset split.

## Evaluation Metrics

- Precision
- Recall
- F1-score
- mAP
- Inference time
- Model size
- Memory usage

## Project Structure

- `dataset/` - Dataset configuration
- `dataset_preparation/` - Dataset preparation notebooks
- `training/` - Model training
- `evaluation/` - Model evaluation
- `prediction/` - Object prediction

## Technologies

- Python
- PyTorch
- Ultralytics YOLO
- OpenCV
- Google Colab
