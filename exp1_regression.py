
# IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score

# LOAD DATASET
df = pd.read_csv("datasets/dataset.csv")

print("Original Dataset:")
print(df.head())

# DATA CLEANING
df = df.drop_duplicates()

df['Hours'] = pd.to_numeric(df['Hours'], errors='coerce')
df['Marks'] = pd.to_numeric(df['Marks'], errors='coerce')

df['Hours'] = df['Hours'].fillna(df['Hours'].median())
df['Marks'] = df['Marks'].fillna(df['Marks'].median())

df = df.dropna(subset=['Result'])

print("Missing Values:")
print(df.isnull().sum())

# -------------------------------
# LINEAR REGRESSION
# -------------------------------

X = df[['Hours']]
y = df['Marks']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("Linear Regression")
print("Predictions:", pred)
print("MSE:", mean_squared_error(y_test, pred))
print("R2 Score:", r2_score(y_test, pred))

# LINEAR REGRESSION GRAPH
plt.scatter(X_test['Hours'], y_test, label='Actual')
plt.scatter(X_test['Hours'], pred, label='Predicted')
plt.xlabel("Hours")
plt.ylabel("Marks")
plt.title("Linear Regression")
plt.legend()
plt.show()

# -------------------------------
# LOGISTIC REGRESSION
# -------------------------------

X = df[['Hours']]
y = df['Result']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

model = LogisticRegression()
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("Logistic Regression")
print("Predictions:", pred)
print("Accuracy:", accuracy_score(y_test, pred))

# LOGISTIC REGRESSION GRAPH
plt.scatter(X_test[:, 0], pred)
plt.xlabel("Standardized Hours")
plt.ylabel("Predicted Result")
plt.title("Logistic Regression")
plt.show()
