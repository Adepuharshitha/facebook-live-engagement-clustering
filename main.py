import pandas as pd
import os
from src.data_preprocessing import preprocess_data
from src.clustering_model import apply_kmeans, save_cluster_visualizations, save_elbow_method_plot

def main():
    print("Loading valid dataset...")
    data_path = "data/Live.csv"
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}. Please run fetch_data.py first.")
        return

    df = pd.read_csv(data_path)
    
    print("Preprocessing data...")
    scaled_data, feature_cols = preprocess_data(df)
    
    print("Evaluating K-Means with Elbow Method...")
    save_elbow_method_plot(scaled_data, max_k=10)
    print("Saved elbow plot to outputs/elbow_method_plot.png")
    
    print("Applying K-Means Clustering (K=4)...")
    clusters, model = apply_kmeans(scaled_data, k=4)
    
    df["Cluster"] = clusters
    
    print("Saving visualizations...")
    save_cluster_visualizations(df, feature_cols)
    print("Saved cluster plot to outputs/cluster_visualization.png")
    
    print("Generating cluster summary...")
    # Generate insights based on the grouped means
    summary = df.groupby('Cluster')[feature_cols].mean()
    print("\nCluster Means for Features:")
    print(summary)
    
    os.makedirs('outputs', exist_ok=True)
    with open('outputs/insights.txt', 'w') as f:
        f.write("Cluster Analysis Summary\n")
        f.write("========================\n\n")
        f.write("Mean feature values for each cluster:\n")
        f.write(summary.to_string())
        
    print("\nSuccessfully rewrote and executed the pipeline! Project outputs are available in the 'outputs' directory.")

if __name__ == "__main__":
    main()