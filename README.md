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
- **Web Framework:** Streamlit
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

## 5. Web Application
This project has been transformed into a fully interactive web application using **Streamlit**. 
Users can upload their own datasets, select features, choose the number of clusters interactively, and immediately see the results and business insights.

## 6. How to Run Locally

### Prerequisites
Make sure you have Python installed. Install the required dependencies:
```bash
pip install -r requirements.txt
```

### Option A: Run the Web Dashboard
```bash
streamlit run app.py
```
This will open a new tab in your default web browser containing the interactive Customer Segmentation Dashboard.

### Option B: Command-Line Scripts
1. **Generate Dataset (if needed):**
   ```bash
   python generate_data.py
   ```
   This will generate a `dataset.csv` file.

2. **Run the Segmentation Model:**
   ```bash
   python customer_segmentation.py
   ```

## 7. Uploading to GitHub & Deploying Live

To publish this project on your GitHub account and host it for free:

1. Log into your [GitHub account](https://github.com/) and create a new public repository named `customer-segmentation`.
2. Open your terminal/command prompt, navigate to the project folder, and run:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: Customer Segmentation Web App"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/customer-segmentation.git
   ```bash
   git push -u origin main
   ```
3. **Deploy the Web App:** 
   Go to [Streamlit Community Cloud](https://streamlit.io/cloud), log in with your GitHub account, click "New App", select your `customer-segmentation` repository, and set the Main file path to `app.py`. Click "Deploy"! You will receive a live web link that anyone can visit.

## 8. Advantages
- Better customer understanding
- Targeted marketing strategies
- Increased profit and efficiency
- Personalized services

## 9. Limitations
- Requires proper selection of K (number of clusters)
- Sensitive to outliers
- Results highly depend on data quality

## 10. Future Enhancements
- Use advanced clustering algorithms (e.g., DBSCAN, Hierarchical Clustering)
- Implement real-time customer segmentation
- Integration with external CRM systems
- Incorporate AI-based product recommendation systems based on cluster labels

## 11. Conclusion
Customer segmentation is a powerful tool that helps businesses identify their most valuable customers, improve targeted marketing strategies, and make data-driven decisions. Implementing clustering techniques like K-Means provides an efficient, scalable, and automated solution to customer management.
