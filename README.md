# Customer Segmentation using K-Means Clustering Algorithm

## 1. Objective
The main objectives of this project are:
- Group customers based on similar characteristics
- Identify different types of customers
- Help businesses improve marketing strategies
- Increase sales and customer satisfaction

## 2. Problem Statement
Businesses often have large numbers of customers, but treating all customers the same leads to:
- Inability to identify high-value customers
- Wasted marketing resources

This project aims to segment customers into meaningful groups using clustering techniques to provide actionable insights.

## 3. Technologies Used
- **Programming Language:** Python
- **Libraries:** Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn
- **Tools:** Jupyter Notebook / Google Colab (Code is provided as Python scripts as well)

## 4. Dataset
The dataset contains the following features:
- **Customer_ID:** Unique ID
- **Age:** Customer age
- **Gender:** Male/Female
- **Annual_Income:** Income in standard currency
- **Spending_Score:** Score assigned by the business based on customer behavior and spending nature (1-100)
- **Purchase_Frequency:** Number of purchases

*(A mock dataset can be generated using `generate_data.py` if not provided.)*

## 5. System Modules and Methodology
1. **Data Collection:** Loading data from CSV.
2. **Data Preprocessing:** Handling missing values, encoding categorical data (`Gender`), and scaling.
3. **Feature Selection:** Selecting `Annual_Income` and `Spending_Score` for segmentation.
4. **Clustering Algorithm (Elbow Method):** Finding the optimal value of K (number of clusters).
5. **Model Training:** Training the K-Means model.
6. **Cluster Visualization:** Visualizing clusters on a scatter plot.
7. **Analysis & Interpretation:** Deriving business insights based on the formed clusters.

## 6. How to Run Locally

### Prerequisites
Make sure you have Python installed. Install the required dependencies:
```bash
pip install -r requirements.txt
```

### Steps to Execute
1. **Generate Dataset (if needed):**
   ```bash
   python generate_data.py
   ```
   This will generate a `dataset.csv` file.

2. **Run the Segmentation Model:**
   ```bash
   python customer_segmentation.py
   ```
   This script will:
   - Perform the analysis.
   - Save the Elbow Method plot as `elbow_method.png`.
   - Save the Cluster Visualization as `cluster_visualization.png`.
   - Save the segmented data as `segmented_customers.csv`.
   - Print business insights to the console.

### Running in Jupyter Notebook / Google Colab
You can simply copy the contents of `customer_segmentation.py` into a new Google Colab notebook cell or local Jupyter Notebook, upload `dataset.csv`, and run the cell.
*(Alternatively, you can convert the `.py` to `.ipynb` using tools like `pweave` or `jupytext`.)*

## 7. Uploading to GitHub

To publish this project on your GitHub account, follow these steps:

1. Log into your [GitHub account](https://github.com/) and create a new repository. Name it `customer-segmentation`.
2. Open your terminal/command prompt, navigate to the project folder, and run:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: Customer Segmentation using K-Means"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/customer-segmentation.git
   git push -u origin main
   ```
*(Replace `YOUR_USERNAME` with your actual GitHub username).*
