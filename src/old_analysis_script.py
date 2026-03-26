# Facebook Live Sellers Engagement Analysis and Clustering

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Load Dataset
df = pd.read_csv("Live.csv")

# Display first rows
print(df.head())

# Dataset Information
print(df.info())

# Statistical Summary
print(df.describe())

# -----------------------------
# Data Preprocessing
# -----------------------------

# Drop unnecessary columns
df.drop(['status_id','status_published'], axis=1, inplace=True)

# Check missing values
print(df.isnull().sum())

# -----------------------------
# Exploratory Data Analysis
# -----------------------------

# Correlation heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()

# -----------------------------
# Feature Selection
# -----------------------------

X = df[['num_reactions','num_comments','num_shares','num_likes','num_loves']]

# -----------------------------
# Feature Scaling
# -----------------------------

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# Elbow Method
# -----------------------------

wcss = []

for i in range(1,11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(6,4))
plt.plot(range(1,11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

# -----------------------------
# Apply K-Means Clustering
# -----------------------------

kmeans = KMeans(n_clusters=4, random_state=42)

df['Cluster'] = kmeans.fit_predict(X_scaled)

# Display cluster results
print(df.head())

# -----------------------------
# Cluster Visualization
# -----------------------------

plt.figure(figsize=(8,6))
plt.scatter(df['num_reactions'], df['num_comments'], c=df['Cluster'])

plt.xlabel("Reactions")
plt.ylabel("Comments")
plt.title("Facebook Engagement Clusters")

plt.show()

# -----------------------------
# Cluster Analysis
# -----------------------------

cluster_summary = df.groupby('Cluster').mean()

print(cluster_summary)