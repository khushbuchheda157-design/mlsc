
# IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# LOAD DATASET
df = pd.read_csv("datasets/dataset.csv")

print(df.head())

# DATA CLEANING
df = df.drop_duplicates()

# Separate features and target
X = df.drop(columns=['Target'])
X = pd.get_dummies(X, drop_first=True)

# Convert to numerical values
X = X.apply(pd.to_numeric, errors='coerce')

# Fill missing values
imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)

y = df['Target']

# FEATURE SCALING
sc = StandardScaler()
X_scaled = sc.fit_transform(X)

# -------------------------------
# PCA
# -------------------------------

pca = PCA(n_components=2)
pca_result = pca.fit_transform(X_scaled)

print("PCA Result:")
print(pca_result)

print("Explained Variance:")
print(pca.explained_variance_ratio_)

plt.scatter(pca_result[:, 0], pca_result[:, 1])
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA Graph")
plt.show()

# -------------------------------
# SVD
# -------------------------------

svd = TruncatedSVD(n_components=2)
svd_result = svd.fit_transform(X_scaled)

print("SVD Result:")
print(svd_result)

plt.scatter(svd_result[:, 0], svd_result[:, 1])
plt.xlabel("Component 1")
plt.ylabel("Component 2")
plt.title("SVD Graph")
plt.show()

# -------------------------------
# LDA
# -------------------------------

if y.nunique() >= 2:
    n_components = min(2, y.nunique()-1, X_scaled.shape[1])

    lda = LinearDiscriminantAnalysis(n_components=n_components)
    lda_result = lda.fit_transform(X_scaled, y)

    print("LDA Result:")
    print(lda_result)

    plt.scatter(
        lda_result[:, 0],
        np.zeros(len(lda_result)),
        c=pd.factorize(y)[0]
    )
    plt.xlabel("LDA Component")
    plt.title("LDA Graph")
    plt.show()
else:
    print("LDA requires at least two classes.")
