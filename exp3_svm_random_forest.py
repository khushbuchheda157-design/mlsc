
# IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# LOAD DATASET
df = pd.read_csv("datasets/dataset.csv")

print(df.head())

# DATA CLEANING
df = df.drop_duplicates()
df = df.dropna(subset=['Target'])

X = df.drop('Target', axis=1)
y = df['Target']

# Convert categorical columns
X = pd.get_dummies(X, drop_first=True)

# Handle missing values
imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)

# SPLIT DATASET
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# FEATURE SCALING
sc = StandardScaler()

X_train_scaled = sc.fit_transform(X_train)
X_test_scaled = sc.transform(X_test)

# -------------------------------
# SVM
# -------------------------------

svm = SVC()
svm.fit(X_train_scaled, y_train)

pred_svm = svm.predict(X_test_scaled)

svm_acc = accuracy_score(y_test, pred_svm)

print("SVM Accuracy:", svm_acc)
print("SVM Confusion Matrix:")
print(confusion_matrix(y_test, pred_svm))

# -------------------------------
# RANDOM FOREST
# -------------------------------

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

pred_rf = rf.predict(X_test)

rf_acc = accuracy_score(y_test, pred_rf)

print("Random Forest Accuracy:", rf_acc)
print("Random Forest Confusion Matrix:")
print(confusion_matrix(y_test, pred_rf))

# COMPARISON GRAPH
models = ['SVM', 'Random Forest']
accuracies = [svm_acc, rf_acc]

plt.bar(models, accuracies)
plt.xlabel("Algorithms")
plt.ylabel("Accuracy")
plt.title("SVM vs Random Forest")
plt.ylim(0, 1)
plt.show()

# CONFUSION MATRIX GRAPH
plt.imshow(confusion_matrix(y_test, pred_rf), cmap='Blues')
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.show()
