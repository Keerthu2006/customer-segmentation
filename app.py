import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Customer Segmentation App", layout="wide", page_icon="📊")

# --- Title and Description ---
st.title("📊 Customer Segmentation Dashboard")
st.markdown("""
This web application segments customers into distinct groups using the **K-Means Clustering Algorithm**.
You can upload your own customer dataset or use the default generated dataset.
""")

# --- Sidebar for user inputs ---
st.sidebar.header("User Options")
uploaded_file = st.sidebar.file_uploader("Upload your input CSV file", type=["csv"])

n_clusters_input = st.sidebar.slider("Select Number of Clusters (K)", min_value=2, max_value=10, value=5, step=1)

# --- Data Loading ---
@st.cache_data
def load_data(file):
    if file is not None:
        df = pd.read_csv(file)
    else:
        # Load default dataset if exists, else show error
        try:
            df = pd.read_csv('dataset.csv')
        except FileNotFoundError:
            st.error("Default 'dataset.csv' not found. Please run 'generate_data.py' first or upload a file.")
            st.stop()
    return df

df = load_data(uploaded_file)

st.subheader("1. Data Preview")
st.write(f"Dataset Shape: {df.shape[0]} rows and {df.shape[1]} columns")
st.dataframe(df.head())

# --- Data Preprocessing ---
def preprocess_data(data):
    df_clean = data.copy()
    if df_clean.isnull().sum().any():
        df_clean = df_clean.dropna()
        st.warning("Missing values were found and dropped.")
    
    if 'Gender' in df_clean.columns:
        df_clean['Gender'] = df_clean['Gender'].map({'Male': 1, 'Female': 0, 'male': 1, 'female': 0})
    return df_clean

df_processed = preprocess_data(df)

# Feature Selection
st.sidebar.subheader("Feature Selection")
available_features = [col for col in df_processed.columns if pd.api.types.is_numeric_dtype(df_processed[col]) and col != 'Customer_ID']

if len(available_features) < 2:
    st.error("Dataset must contain at least two numeric features for clustering.")
    st.stop()

# Default selection assuming Standard Dataset
default_f1 = 'Annual_Income' if 'Annual_Income' in available_features else available_features[0]
default_f2 = 'Spending_Score' if 'Spending_Score' in available_features else available_features[1]

feature_x = st.sidebar.selectbox("Select X-axis Feature", available_features, index=available_features.index(default_f1))
feature_y = st.sidebar.selectbox("Select Y-axis Feature", available_features, index=available_features.index(default_f2))

if feature_x == feature_y:
    st.warning("Please select two different features for clustering and visualization.")
    st.stop()

X = df_processed[[feature_x, feature_y]].copy()

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- Clustering & Visualization ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("2. Elbow Method (Finding Optimal K)")
    wcss = []
    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)

    fig_elbow, ax_elbow = plt.subplots(figsize=(8, 5))
    ax_elbow.plot(range(1, 11), wcss, marker='o', linestyle='--')
    ax_elbow.set_title('Elbow Method for Optimal K')
    ax_elbow.set_xlabel('Number of Clusters (K)')
    ax_elbow.set_ylabel('WCSS')
    st.pyplot(fig_elbow)

with col2:
    st.subheader(f"3. Cluster Visualization (K={n_clusters_input})")
    
    # Train Model
    kmeans = KMeans(n_clusters=n_clusters_input, init='k-means++', random_state=42)
    clusters = kmeans.fit_predict(X_scaled)
    df_processed['Cluster'] = clusters
    
    fig_cluster, ax_cluster = plt.subplots(figsize=(8, 5))
    sns.scatterplot(
        x=X[feature_x], 
        y=X[feature_y], 
        hue=clusters, 
        palette='viridis', 
        s=100, 
        alpha=0.7, 
        legend='full',
        ax=ax_cluster
    )
    
    # Unscale centroids
    centroids = X.groupby(clusters).mean()
    ax_cluster.scatter(centroids[feature_x], centroids[feature_y], s=200, c='red', marker='X', label='Centroids')
    
    ax_cluster.set_title(f'Customer Segments based on {feature_x} and {feature_y}')
    ax_cluster.set_xlabel(feature_x.replace('_', ' '))
    ax_cluster.set_ylabel(feature_y.replace('_', ' '))
    ax_cluster.legend()
    ax_cluster.grid(True, linestyle='--', alpha=0.5)
    st.pyplot(fig_cluster)

# --- Analysis & Interpretation ---
st.subheader("4. Cluster Analysis")
st.write("Average values for each cluster:")

# Calculate means for numeric columns only
numeric_cols = df_processed.select_dtypes(include=[np.number]).columns.tolist()
cluster_analysis = df_processed.groupby('Cluster')[numeric_cols].mean().round(2)

# Drop Customer_ID and Cluster itself from analysis table if present
cols_to_drop = [col for col in ['Customer_ID', 'Cluster'] if col in cluster_analysis.columns]
if cols_to_drop:
    cluster_analysis = cluster_analysis.drop(columns=cols_to_drop)

st.dataframe(cluster_analysis.style.highlight_max(axis=0, color='lightgreen'))

# Provide basic insights if using the default features
if feature_x == 'Annual_Income' and feature_y == 'Spending_Score' and n_clusters_input == 5:
    st.subheader("Business Insights Interpretation")
    insights = []
    for cluster_id, row in cluster_analysis.iterrows():
        income = "High" if row['Annual_Income'] > 70000 else ("Low" if row['Annual_Income'] < 40000 else "Moderate")
        spending = "High" if row['Spending_Score'] > 65 else ("Low" if row['Spending_Score'] < 35 else "Moderate")
        
        insight = f"**Cluster {cluster_id}** -> {income} income, {spending} spending. "
        
        if income == "High" and spending == "High":
            insight += "Premium Customers: Target with premium products and loyalty programs."
        elif income == "Low" and spending == "High":
            insight += "Careless Spenders: Offer targeted promotions to maintain engagement."
        elif income == "High" and spending == "Low":
            insight += "Careful Spenders: High potential. Use personalized marketing to increase their spending."
        elif income == "Low" and spending == "Low":
            insight += "Budget Customers: Focus on discount offers and essential items."
        else:
            insight += "Standard Customers: Moderate spenders and earners. Standard marketing strategies apply."
            
        insights.append(insight)
    
    for ins in insights:
        st.write("- " + ins)

# --- Download Segmented Data ---
st.subheader("5. Download Results")
csv = df_processed.to_csv(index=False).encode('utf-8')
st.download_button(
    label="Download Segmented Data as CSV",
    data=csv,
    file_name='segmented_customers.csv',
    mime='text/csv',
)
