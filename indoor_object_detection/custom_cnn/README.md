# Custom CNN for Indoor Object Detection

## Overview
This module contains a custom lightweight CNN-based object detection model developed for the AI-Powered Smart Glasses project.

The model is designed to detect six indoor object classes and support indoor awareness for visually impaired users.

## Object Classes

| Class ID | Class |
|---|---|
| 0 | Chair |
| 1 | Table |
| 2 | Door |
| 3 | Stairs |
| 4 | Person |
| 5 | Sofa |

## Architecture
- Custom CNN backbone
- Feature Pyramid Network (FPN)
- Three-scale detection head
- Anchor-based object detection

## Project Structure
- `models/` – CNN model architecture
- `data/` – Dataset loading and preprocessing
- `training/` – Target assignment, loss function and training script

## Dataset
The combined indoor dataset contains 3,828 images across six classes.

Dataset splits:
- Training: 2,679 images
- Validation: 766 images
- Testing: 383 images

## Technologies
- Python
- PyTorch
- OpenCV
- NumPy
- Google Colab

## Development Status
The architecture and initial training pipeline have been implemented and tested. Further training, evaluation and optimisation are ongoing.
