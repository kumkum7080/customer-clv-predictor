import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

def segment_customers(results_df, num_clusters=4):
    """
    Normalizes predicted metrics and applies K-Means clustering.
    Segments are mapped to descriptive names ordered by average CLV.
    """
    df = results_df.copy()
    
    # Features to cluster on
    features = ['frequency', 'recency', 'p_alive', 'clv_12m']
    
    # Scale features
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df[features])
    
    # Fit K-Means
    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(scaled_features)
    
    # Reorder clusters by average 12-month CLV (so higher cluster numbers mean higher CLV)
    cluster_clv_means = df.groupby('cluster')['clv_12m'].mean().sort_values()
    cluster_mapping = {old_c: new_c for new_c, old_c in enumerate(cluster_clv_means.index)}
    df['cluster'] = df['cluster'].map(cluster_mapping)
    
    # Define Segment Names based on reordered cluster index (0 = Lowest CLV, 3 = Highest CLV)
    segment_names = {
        0: "Hibernating / Low Value",
        1: "At Risk / Moderate Value",
        2: "Loyal Customers / Potential",
        3: "Champions / High Value"
    }
    
    # Fallback names in case cluster count is different from 4
    if num_clusters != 4:
        segment_names = {i: f"Segment {i+1}" for i in range(num_clusters)}
        
    df['segment'] = df['cluster'].map(segment_names)
    
    return df
