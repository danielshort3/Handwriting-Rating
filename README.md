# Handwriting Rating

## What the saved model actually recognizes

The May 2025 weights recognized 9,908 of 10,000 MNIST test images (99.08%)
and 80 of 110 handwritten digits from one writer (72.73%). All 11 nines
were wrong. The model called eight of them eights and the other three ones.
I would collect examples from more writers before generalizing beyond this sample.

Run `python evaluate_checkpoint.py` from this repository with Python 3.13,
PyTorch 2.15 CPU, NumPy 2.5 and Pillow 13. The script loads only tensor weights,
prints their checksum and writes [per-image results](personal-predictions.csv).
Rows follow sorted JPG paths by digit and filename. The sample images are resized
to 28 × 28 with bilinear interpolation, converted to grayscale and inverted.
Each image counts once. For example, 80 / 110 is independent of batch order.

The historical notebooks show different runs and average batch percentages
without weighting the last short batch. Their numbers do not measure this
checkpoint by the same procedure. MNIST test performance informed model selection.
Keep new writers out of both training and model choice for a fresh validation.
This task measures recognition of digits, not the legibility of prose.

This repository contains a project for handwriting recognition utilizing the MNIST dataset with PyTorch. The project explores three different models with varying complexity, evaluates their performance, and makes predictions on a custom dataset.

## Table of Contents
- [Introduction](#introduction)
- [Data Preparation](#data-preparation)
- [Model Definitions](#model-definitions)
    - [Model 1](#model-1)
    - [Model 2](#model-2)
    - [Model 3](#model-3)
- [Custom Dataset](#custom-dataset)
- [Installation](#installation)
- [Usage](#usage)

## Introduction

In this project, we load and transform the MNIST dataset, then define and implement three models of increasing complexity: a simple linear model, a TinyVGG-based model, and a VGG16-based model. I then compare the best model with my own personal handwriting to see which digits are the most legible based on the standards of the MNIST handwritten characters.

## Data Preparation

- The MNIST dataset is loaded and transformed using `torchvision`.
- Data is split into training and testing sets.

## Model Definitions

### Model 1
A simple model with only linear layers.

### Model 2
A more complex model based on the TinyVGG architecture.

### Model 3
The most complex model based on the VGG16 architecture.

## Custom Dataset

- A custom dataset loader is implemented to make predictions on new data.
- The best model is used to make predictions on the custom dataset.
- Results are visualized with confusion matrices and accuracy charts.

## Installation

1. Clone the repository:
    ```bash
    git clone https://github.com/danielshort3/handwriting-rating.git
    cd handwriting-rating
    ```

2. Install the required packages:
   ```bash
   pip install torch torchvision matplotlib tqdm pandas mlxtend
   ```

## Usage
1. Run the notebook: Execute the provided notebook to train models, evaluate them, and make predictions.
2. Make predictions on custom data: Place your custom images in the specified directory and run the prediction cells.


