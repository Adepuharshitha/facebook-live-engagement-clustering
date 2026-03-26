import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess_data(df):
    """
    Preprocess the Facebook Live dataset.
    Extracts relevant engagement metrics, handles missing values, and scales the features.
    """
    # Define features to use for clustering based on engagement
    feature_cols = ['num_reactions', 'num_comments', 'num_shares', 'num_likes', 'num_loves']
    
    # Ensure all selected features exist in the dataframe
    missing_cols = [col for col in feature_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns in dataset: {missing_cols}")
        
    features = df[feature_cols].copy()
    
    # Handle missing values if any
    features.fillna(features.median(), inplace=True)
    
    # Scale the features
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(features)
    
    return scaled_data, feature_cols