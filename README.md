# Waste Classification CNN

## Overview
This project classifies household recyclables (glass, metal, paper and plastic) from images. It fine-tunes a pre-trained ResNet-18 in PyTorch, compares a baseline against data augmentation, analyses where the model makes mistakes, and tests how well it generalises to real-world images from outside the original dataset.

## Dataset
- Four-class subset of the TrashNet dataset: glass, metal, paper and plastic. Split 70/15/15 into training, validation and test sets with a fixed random seed (42).
- New-domain test set: 40 images collected from Google Images (10 per class), with more varied backgrounds, lighting, scale and clutter than TrashNet. These images were not used for training or model selection.
- The image data is not included in this repository.

## Approach
- Model: ResNet-18 with ImageNet pre-trained weights, final layer replaced with 4 outputs
- Training: Adam optimiser (learning rate 0.001), batch size 32, 10 epochs, images resized to 224 x 224
- Baseline: resizing only
- Augmentation: random resized crop, horizontal flip and random rotation (15 degrees)
- Targeted improvement: the same augmentation plus brightness and contrast jitter, chosen because errors involved lighting and reflections
- Evaluation: accuracy and macro-F1, a confusion matrix, and a review of misclassified images

## Results

Original TrashNet test set:

| Setup | Accuracy | Macro-F1 |
|---|---|---|
| Baseline | 0.756 | 0.749 |
| Augmentation | 0.786 | 0.777 |
| Augmentation with brightness and contrast jitter | 0.823 | 0.812 |

New-domain test set (40 Google Images):

| Setup | Accuracy | Macro-F1 |
|---|---|---|
| Baseline | 0.225 | 0.210 |
| Augmentation with brightness and contrast jitter | 0.450 | 0.437 |

- Errors were mostly between glass, plastic and metal, which look alike under reflections and varied lighting. Paper was classified most reliably.
- Augmentation improved results on the original test set. The brightness and contrast jitter roughly doubled accuracy on the real-world images, but 0.45 is still low, so the model does not yet generalise well outside TrashNet.

## Limitations
- Each setup was trained once, so small differences may be within run-to-run variation.
- The new-domain test set has only 40 images.
- Only four material classes are covered.

## Technical stack
Python, PyTorch, torchvision, scikit-learn, NumPy, pandas, Matplotlib, Google Colab

## Repository contents
- `waste-classification-cnn.ipynb`: full implementation and analysis
- `README.md`: project documentation

## How to run
1. Open the notebook in Google Colab.
2. When prompted, upload the dataset zip (`Task3.zip`, one folder per class) and the new-domain test images (`new test.zip`).
3. Run all cells.
