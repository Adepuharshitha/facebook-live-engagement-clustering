import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
import os

def apply_kmeans(data, k=4):
    """
    Apply KMeans clustering to the dataset.
    """
    model = KMeans(n_clusters=k, random_state=42, n_init='auto')
    clusters = model.fit_predict(data)
    return clusters, model

def save_cluster_visualizations(df, feature_cols):
    """
    Saves a scatter plot visualization of the clusters.
    """
    os.makedirs('outputs', exist_ok=True)
    
    plt.figure(figsize=(8, 6))
    # Plot using first two features for simplicity
    sns.scatterplot(
        x=df[feature_cols[0]], 
        y=df[feature_cols[1]], 
        hue=df['Cluster'], 
        palette='viridis',
        alpha=0.6
    )
    plt.title("Facebook Live Engagement Clusters")
    plt.xlabel(feature_cols[0])
    plt.ylabel(feature_cols[1])
    plt.legend(title='Cluster')
    plt.savefig('outputs/cluster_visualization.png')
    plt.close()

def save_elbow_method_plot(data, max_k=10):
    """
    Evaluate different K values using the Elbow method and save the plot.
    """
    os.makedirs('outputs', exist_ok=True)
    wcss = []
    
    for i in range(1, max_k + 1):
        kmeans = KMeans(n_clusters=i, random_state=42, n_init='auto')
        kmeans.fit(data)
        wcss.append(kmeans.inertia_)
        
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, max_k + 1), wcss, marker='o', linestyle='--')
    plt.title("Elbow Method for Optimal K")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Within-Cluster Sum of Squares (WCSS)")
    plt.xticks(range(1, max_k + 1))
    plt.grid(True)
    plt.savefig('outputs/elbow_method_plot.png')
    plt.close()