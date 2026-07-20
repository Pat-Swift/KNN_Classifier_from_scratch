#Patrick Swift M4 Option 2

import numpy as np


class KNNClassifier:

    def __init__(self, k):
        # Save the number of neighbors to use
        self.k = k

        # Training data will be stored here
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        # Store the training data
        self.X_train = np.array(X)
        self.y_train = np.array(y)

    def predict(self, X):
        # Store all predictions in a list
        predictions = []

        # Make a prediction for each row in X
        for sample in X:
            prediction = self.predict_one(sample)
            predictions.append(prediction)

        return np.array(predictions)

    def predict_one(self, sample):
        # Calculate the distance from the sample to every row in the training data
        # just the Euclidean formula
        distances = np.sqrt(
            np.sum((self.X_train - sample) ** 2, axis=1)
        )

        # Get the indexes of the closest k rows
        nearest_indexes = np.argsort(distances)[:self.k]

        # Get the labels of the closest rows
        nearest_labels = self.y_train[nearest_indexes]

        # Count how many times each label appears
        labels, counts = np.unique(
            nearest_labels,
            return_counts=True
        )

        # Return the label with the most votes
        return labels[np.argmax(counts)]
