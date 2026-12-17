
# Dataset Preparation

This directory contains the scripts and documentation used to prepare the indoor object detection dataset.

## Dataset Sources

Five prepared YOLO-format datasets were combined:

1. HomeObjects3K Filtered
2. Person YOLO
3. Tables YOLO
4. Stairs YOLO
5. Doors YOLO Final

## Dataset Preparation Process

- Dataset extraction
- Class ID verification
- Image and annotation validation
- Dataset merging
- Near-duplicate image detection
- Train, validation and test splitting
- Final dataset validation

## Final Dataset Statistics

- Images: 3,828
- Annotation files: 3,828
- Annotated objects: 12,816
- Classes: 6

## Class Mapping

| ID | Class |
|---|---|
| 0 | Chair |
| 1 | Table |
| 2 | Door |
| 3 | Stairs |
| 4 | Person |
| 5 | Sofa |

The final dataset archive is stored separately in Google Drive.
