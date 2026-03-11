"""
SVM Kernel Performance Analysis
Compares linear and RBF kernel SVMs on classification accuracy.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Load dataset (assumes data.csv exists in project root)
dataset = pd.read_csv("data.csv")

# Separate features (X) and target (y)
X = dataset.drop("label", axis=1)
y = dataset["label"]

# Train-test split: 75% training, 25% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Train Linear Kernel SVM
linear_svm = SVC(kernel="linear")
linear_svm.fit(X_train, y_train)
linear_predictions = linear_svm.predict(X_test)
linear_accuracy = accuracy_score(y_test, linear_predictions)

# Train RBF Kernel SVM
rbf_svm = SVC(kernel="rbf")
rbf_svm.fit(X_train, y_train)
rbf_predictions = rbf_svm.predict(X_test)
rbf_accuracy = accuracy_score(y_test, rbf_predictions)

# Determine best model
best_model = "Linear Kernel" if linear_accuracy >= rbf_accuracy else "RBF Kernel"

# Print results
print("\n----- SVM MODEL RESULTS -----\n")
print(f"Linear Kernel Accuracy: {linear_accuracy:.2f}")
print(f"RBF Kernel Accuracy: {rbf_accuracy:.2f}")
print(f"\nBest Model: {best_model}\n")
