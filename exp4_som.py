
# IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from minisom import MiniSom
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer

# LOAD DATASET
df = pd.read_csv("datasets/dataset.csv")

print(df.head())

# DATA CLEANING
df = df.drop_duplicates()

X = df.select_dtypes(include=np.number)

# Remove columns that contain no useful variation
X = X.loc[:, X.nunique() > 1]

# Fill missing values
imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)

# NORMALIZATION
sc = MinMaxScaler()
X = sc.fit_transform(X)

# CREATE SOM
som = MiniSom(
    x=7,
    y=7,
    input_len=X.shape[1],
    sigma=1.0,
    learning_rate=0.5
)

# INITIALIZE SOM
som.random_weights_init(X)

# TRAIN SOM
som.train_random(X, 100)

print("SOM Training Completed")

# VISUALIZATION
plt.figure(figsize=(8, 6))

for x in X:
    winner = som.winner(x)
    plt.scatter(winner[0], winner[1])

plt.title("Self Organizing Map")
plt.xlabel("X Coordinate")
plt.ylabel("Y Coordinate")
plt.grid()
plt.show()

# DISTANCE MAP
plt.figure(figsize=(8, 6))
plt.imshow(som.distance_map().T, cmap='bone_r')
plt.colorbar(label="Distance")
plt.title("SOM Distance Map")
plt.show()
