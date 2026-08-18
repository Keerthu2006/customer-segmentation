import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def load_data(file_path):
    print("--- 1. Data Input Module ---")
    df = pd.read_csv(file_path)
    print(f"Dataset loaded with {df.shape[0]} rows and {df.shape[1]} columns.\n")
    return df

def preprocess_data(df):
    print("--- 2. Data Processing Module ---")
    # Check for missing values
    if df.isnull().sum().any():
        df = df.dropna()
        print("Dropped missing values.")
    
    # Encode categorical data
    df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})
    print("Encoded 'Gender' feature (Male: 1, Female: 0).")
    
    return df

def select_features(df):
    # Select Annual Income and Spending Score for visualization ease, and Age for potentially more dimensions
    features = ['Annual_Income', 'Spending_Score']
    X = df[features].copy()
    
    # Normalize/scale data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("Selected features and scaled data: ", features, "\n")
    return X_scaled, X, features

def apply_elbow_method(X_scaled):
    print("--- 3. Clustering Module (Elbow Method) ---")
    wcss = []
    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, 11), wcss, marker='o', linestyle='--')
    plt.title('Elbow Method for Optimal K')
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('WCSS')
    plt.savefig('elbow_method.png')
    plt.close()
    print("Elbow method graph saved as 'elbow_method.png'.\n")

def train_model(X_scaled, n_clusters=5):
    print(f"--- 4. Model Training Module ---")
    print(f"Training K-Means model with K={n_clusters}...")
    kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=42)
    clusters = kmeans.fit_predict(X_scaled)
    return kmeans, clusters

def visualize_clusters(X, clusters, kmeans, features):
    print("--- 5. Visualization Module ---")
    plt.figure(figsize=(10, 6))
    
    sns.scatterplot(
        x=X[features[0]], 
        y=X[features[1]], 
        hue=clusters, 
        palette='viridis', 
        s=100, 
        alpha=0.7, 
        legend='full'
    )
    
    # We need to unscale the cluster centers to plot them on the original scale
    # Since we only passed X (unscaled) to the scatter plot, we calculate centroids of unscaled data
    centroids = X.groupby(clusters).mean()
    plt.scatter(centroids[features[0]], centroids[features[1]], s=300, c='red', marker='X', label='Centroids')

    plt.title('Customer Segments')
    plt.xlabel(features[0].replace('_', ' '))
    plt.ylabel(features[1].replace('_', ' '))
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig('cluster_visualization.png')
    plt.close()
    print("Cluster visualization saved as 'cluster_visualization.png'.\n")

def analyze_clusters(df, clusters):
    print("--- 6. Analysis Module ---")
    df['Cluster'] = clusters
    
    cluster_analysis = df.groupby('Cluster').agg({
        'Age': 'mean',
        'Annual_Income': 'mean',
        'Spending_Score': 'mean',
        'Purchase_Frequency': 'mean',
        'Gender': 'mean' # Proportion of males
    }).round(2)
    
    print("Cluster Analysis (Average Values):")
    print(cluster_analysis)
    
    print("\nBusiness Insights Interpretation:")
    for cluster_id, row in cluster_analysis.iterrows():
        income = "High" if row['Annual_Income'] > 70000 else ("Low" if row['Annual_Income'] < 40000 else "Moderate")
        spending = "High" if row['Spending_Score'] > 65 else ("Low" if row['Spending_Score'] < 35 else "Moderate")
        
        insight = f"Cluster {cluster_id} -> {income} income, {spending} spending. "
        
        if income == "High" and spending == "High":
            insight += "Premium Customers: Target with premium products and loyalty programs."
        elif income == "Low" and spending == "High":
            insight += "Careless Spenders: Offer targeted promotions to maintain engagement without over-discounting."
        elif income == "High" and spending == "Low":
            insight += "Careful Spenders: High potential. Use personalized marketing to increase their spending."
        elif income == "Low" and spending == "Low":
            insight += "Budget Customers: Focus on discount offers and essential items."
        else:
            insight += "Standard Customers: Moderate spenders and earners. Standard marketing strategies apply."
            
        print(insight)
    
    df.to_csv('segmented_customers.csv', index=False)
    print("\nSegmented dataset saved as 'segmented_customers.csv'.")

def main():
    try:
        # Step 1: Data Collection / Input
        df = load_data('dataset.csv')
        
        # Step 2: Data Preprocessing
        df_processed = preprocess_data(df.copy())
        
        # Step 3: Feature Selection
        X_scaled, X_unscaled, features = select_features(df_processed)
        
        # Step 4: Elbow Method
        apply_elbow_method(X_scaled)
        
        # Step 5 & 6: Apply Algorithm and Train Model
        # From standard customer segmentation, K=5 is usually optimal for Income vs Spending
        kmeans, clusters = train_model(X_scaled, n_clusters=5)
        
        # Step 7: Visualization
        visualize_clusters(X_unscaled, clusters, kmeans, features)
        
        # Step 8: Analysis & Interpretation
        analyze_clusters(df_processed, clusters)
        
    except FileNotFoundError:
        print("Error: 'dataset.csv' not found. Please run 'generate_data.py' first.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
