import pandas as pd
from ucimlrepo import fetch_ucirepo

try:
    print("Fetching dataset...")
    # fetch dataset 
    facebook_live_sellers = fetch_ucirepo(id=488) 
    
    # get features and targets
    X = facebook_live_sellers.data.features
    
    X.to_csv("data/Live.csv", index=False)
    print("Dataset saved to data/Live.csv successfully.")
except Exception as e:
    print(f"Error fetching dataset: {e}")
