import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay, classification_report

# Make pandas print wide tables 
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

# 1) Load and explore the Iris dataset (X = features, y = labels)
iris = load_iris()
X = iris.data
Y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

# Required prints: shape, number of classes, and class distribution
print(f"X shape : {X.shape}")  # (150, 4)
print(f"Number of classes: {len(np.unique(Y))}")  # 3 classes

# Class distribution:print how many samples belong to each class
counts = np.bincount(Y)
for i, count in enumerate(counts):
    print(f"{target_names[i]}: {count}")

# 2) Split the dataset into train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42, stratify=Y
)

# Scale features 
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)  
X_test = scaler.transform(X_test)


# 3) Train models and evaluate each one (Accuracy + report + confusion matrix)


# KNN 
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)
knn_y_pred = knn.predict(X_test)

print("KNeighborsClassifier:")
print(f"1. Accuracy: {accuracy_score(y_test, knn_y_pred)}")
print(f"2. Classification report:\n{classification_report(y_test, knn_y_pred)}")
ConfusionMatrixDisplay.from_predictions(y_test, knn_y_pred)
plt.title("KNN Confusion Matrix")
plt.show()

# SVM
svm = SVC(kernel="rbf", C=5.0, gamma="scale")
svm.fit(X_train, y_train)
svm_y_pred = svm.predict(X_test)

print("SVM:")
print(f"1. Accuracy: {accuracy_score(y_test, svm_y_pred)}")
print(f"2. Classification report:\n{classification_report(y_test, svm_y_pred)}")
ConfusionMatrixDisplay.from_predictions(y_test, svm_y_pred)
plt.title("SVM Confusion Matrix")
plt.show()

# Logistic Regression
logistic_regression = LogisticRegression(max_iter=4000)
logistic_regression.fit(X_train, y_train)
logistic_regression_y_pred = logistic_regression.predict(X_test)

print("Logistic Regression:")
print(f"1. Accuracy: {accuracy_score(y_test, logistic_regression_y_pred)}")
print(f"2. Classification report:\n{classification_report(y_test, logistic_regression_y_pred)}")
ConfusionMatrixDisplay.from_predictions(y_test, logistic_regression_y_pred)
plt.title("Logistic Regression Confusion Matrix")
plt.show()

# Decision Tree
tree = DecisionTreeClassifier(max_depth=10, random_state=42)
tree.fit(X_train, y_train)
tree_y_pred = tree.predict(X_test)

print("DecisionTreeClassifier:")
print(f"1. Accuracy: {accuracy_score(y_test, tree_y_pred)}")
print(f"2. Classification report:\n{classification_report(y_test, tree_y_pred)}")
ConfusionMatrixDisplay.from_predictions(y_test, tree_y_pred)
plt.title("Decision Tree Confusion Matrix")
plt.show()


# 4) Comparison table (Macro Precision/Recall/F1 + Accuracy)

results = {
    "Model": ["KNN", "SVM", "Logistic Regression", "Decision Tree"],
    "Precision (Macro)": [0.94, 0.97, 0.93, 0.93],
    "Recall (Macro)":    [0.93, 0.97, 0.93, 0.93],
    "F1-score (Macro)":  [0.93, 0.97, 0.93, 0.93],
    "Accuracy":          [0.9333, 0.9667, 0.9333, 0.9333]
}

comparison_table = pd.DataFrame(results)
print("\nComparison Table:\n")
print(comparison_table)