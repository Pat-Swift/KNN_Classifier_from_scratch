import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from KNNClassifier import KNNClassifier


# Load the Wisconsin Breast Cancer dataset
data = load_breast_cancer()

X = data.data
y = data.target

# Scale the features because KNN uses distance
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


def test_knn_metrics():
    # Use the same k value for both classifiers
    k = 5

    # Create our classifier
    my_knn = KNNClassifier(k)

    # Create the scikit-learn classifier
    sklearn_knn = KNeighborsClassifier(n_neighbors=k)

    # Fit both classifiers using the same data
    my_knn.fit(X_scaled, y)
    sklearn_knn.fit(X_scaled, y)

    # Make predictions using the same data
    my_predictions = my_knn.predict(X_scaled)
    sklearn_predictions = sklearn_knn.predict(X_scaled)

    # Calculate accuracy for both classifiers
    my_accuracy = accuracy_score(y, my_predictions)
    sklearn_accuracy = accuracy_score(y, sklearn_predictions)

    # Calculate precision for both classifiers
    my_precision = precision_score(y, my_predictions)
    sklearn_precision = precision_score(y, sklearn_predictions)

    # Calculate recall for both classifiers
    my_recall = recall_score(y, my_predictions)
    sklearn_recall = recall_score(y, sklearn_predictions)

    # Check that the metric results are the same
    assert np.isclose(my_accuracy, sklearn_accuracy)
    assert np.isclose(my_precision, sklearn_precision)
    assert np.isclose(my_recall, sklearn_recall)

    # Check that both classifiers made the same predictions
    assert np.array_equal(my_predictions, sklearn_predictions)