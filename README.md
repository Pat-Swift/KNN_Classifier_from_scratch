# KNN Classifier from Scratch

## Project Overview

This project implements a K-nearest neighbors classifier from scratch using Python and NumPy.
This is another project from my Artificiall Intelligence w/ Machine Learning class.

The classifier includes `fit()` and `predict()` methods and uses Euclidean distance to identify the nearest training samples. The predicted class is selected using a majority vote among the closest neighbors. :contentReference[oaicite:0]{index=0} :contentReference[oaicite:1]{index=1}

## How It Works

For each sample, the classifier:

1. Calculates the Euclidean distance between the sample and every training row
2. Sorts the distances
3. Selects the closest `k` neighbors
4. Retrieves their class labels
5. Returns the label with the most votes

## Testing

The custom classifier is tested using the Wisconsin Breast Cancer dataset included with Scikit-learn. The features are standardized before training because KNN is distance-based. :contentReference[oaicite:2]{index=2}

The test compares the custom classifier against Scikit-learn's `KNeighborsClassifier` using the same value of `k` and the same dataset. :contentReference[oaicite:3]{index=3}

The following results are compared:

- Accuracy
- Precision
- Recall
- Predicted class labels

The test passes only when the custom implementation produces the same metrics and predictions as Scikit-learn's implementation. :contentReference[oaicite:4]{index=4}

## Technologies Used

- Python
- NumPy
- Scikit-learn
- Pytest
- IntelliJ IDEA

## Project Files

- `KNNClassifier.py` — Custom KNN classifier implementation
- `test_KNNClassifier.py` — Unit test comparing the custom model with Scikit-learn
- `.gitignore` — Excludes IDE files, virtual environments, caches, and generated files

## Running the Tests

Install the required packages:

```bash
pip install numpy scikit-learn pytest
