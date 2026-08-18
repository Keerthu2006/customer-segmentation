import pandas as pd
import numpy as np

def generate_customer_data(n_samples=200, random_state=42):
    np.random.seed(random_state)
    
    # Generate Customer_ID
    customer_ids = np.arange(1, n_samples + 1)
    
    # Generate Gender (0 for Female, 1 for Male)
    genders = np.random.choice(['Female', 'Male'], size=n_samples)
    
    # Generate clusters implicitly to ensure K-Means has something to find
    # Cluster 1: High Income, High Spending (Premium)
    # Cluster 2: High Income, Low Spending (Careful)
    # Cluster 3: Low Income, High Spending (Careless)
    # Cluster 4: Low Income, Low Spending (Budget)
    # Cluster 5: Medium Income, Medium Spending (Standard)
    
    n_per_cluster = n_samples // 5
    
    incomes = []
    spending_scores = []
    ages = []
    purchase_frequencies = []
    
    for i in range(5):
        if i == 0: # Premium
            inc = np.random.normal(90000, 15000, n_per_cluster)
            spend = np.random.normal(85, 10, n_per_cluster)
            age = np.random.normal(35, 8, n_per_cluster)
            freq = np.random.normal(40, 10, n_per_cluster)
        elif i == 1: # Careful
            inc = np.random.normal(90000, 15000, n_per_cluster)
            spend = np.random.normal(20, 10, n_per_cluster)
            age = np.random.normal(45, 10, n_per_cluster)
            freq = np.random.normal(15, 5, n_per_cluster)
        elif i == 2: # Careless
            inc = np.random.normal(30000, 10000, n_per_cluster)
            spend = np.random.normal(80, 15, n_per_cluster)
            age = np.random.normal(25, 5, n_per_cluster)
            freq = np.random.normal(30, 8, n_per_cluster)
        elif i == 3: # Budget
            inc = np.random.normal(30000, 10000, n_per_cluster)
            spend = np.random.normal(20, 10, n_per_cluster)
            age = np.random.normal(50, 12, n_per_cluster)
            freq = np.random.normal(10, 5, n_per_cluster)
        else: # Standard
            inc = np.random.normal(60000, 10000, n_samples - 4 * n_per_cluster)
            spend = np.random.normal(50, 10, n_samples - 4 * n_per_cluster)
            age = np.random.normal(40, 10, n_samples - 4 * n_per_cluster)
            freq = np.random.normal(20, 8, n_samples - 4 * n_per_cluster)
            
        incomes.extend(inc)
        spending_scores.extend(spend)
        ages.extend(age)
        purchase_frequencies.extend(freq)
        
    # Clip values to realistic ranges
    incomes = np.clip(incomes, 15000, 150000)
    spending_scores = np.clip(spending_scores, 1, 100)
    ages = np.clip(ages, 18, 70)
    purchase_frequencies = np.clip(purchase_frequencies, 1, 100)
    
    # Shuffle the data
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    
    df = pd.DataFrame({
        'Customer_ID': customer_ids,
        'Age': np.array(ages)[indices].astype(int),
        'Gender': np.array(genders)[indices],
        'Annual_Income': np.array(incomes)[indices].astype(int),
        'Spending_Score': np.array(spending_scores)[indices].astype(int),
        'Purchase_Frequency': np.array(purchase_frequencies)[indices].astype(int)
    })
    
    df.to_csv('dataset.csv', index=False)
    print("Generated synthetic dataset and saved as 'dataset.csv'")

if __name__ == "__main__":
    generate_customer_data()
