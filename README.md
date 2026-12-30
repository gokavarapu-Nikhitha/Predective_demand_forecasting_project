# 📊 Predictive Demand Forecasting

### Machine Learning-Based Demand Prediction for E-Commerce and Supply Chain Management

## 📌 Project Overview

Predictive Demand Forecasting is a machine learning-based project designed to analyze historical sales and demand data to predict future product demand.

The project aims to help e-commerce businesses and supply chain teams make better inventory planning decisions, understand demand patterns, reduce overstocking and minimize stockout risks.

By using historical transaction data, data preprocessing, feature engineering and machine learning algorithms, the system generates demand predictions and presents insights through an interactive Streamlit dashboard.

## 🎯 Project Objectives

- Analyze historical sales and transaction data.
- Identify daily, weekly and monthly demand patterns.
- Perform data cleaning and preprocessing.
- Develop meaningful features for demand prediction.
- Train and compare multiple machine learning models.
- Predict future product demand.
- Visualize demand trends through an interactive dashboard.
- Support better inventory and supply chain planning.

## 🏢 Business Domain

**Domain:** E-Commerce and Supply Chain Management

**Business Problem:**

E-commerce businesses often face challenges in estimating future product demand. Incorrect demand estimation can lead to excess inventory, stock shortages, increased operational costs and customer dissatisfaction.

**Proposed Solution:**

Develop a predictive demand forecasting system that uses historical transaction data and machine learning techniques to estimate future demand and provide useful business insights.

## 👥 Stakeholders

- Inventory Managers
- Supply Chain Managers
- E-Commerce Business Owners
- Sales and Operations Teams
- Business Analysts
- Data Analysts

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Plotly | Interactive charts |
| Streamlit | Dashboard development |
| Git & GitHub | Version control |

## ⚙️ Project Workflow

1. **Data Collection** – Collect historical transaction and sales data.
2. **Data Preprocessing** – Clean the dataset, handle missing values and remove duplicates.
3. **Exploratory Data Analysis** – Analyze sales trends, demand patterns and product performance.
4. **Feature Engineering** – Create date-based, lag and rolling statistical features.
5. **Model Development** – Train multiple machine learning regression models.
6. **Model Evaluation** – Compare model performance using MAE, RMSE and R².
7. **Demand Prediction** – Generate demand forecasts using the selected model.
8. **Dashboard Development** – Present forecasting insights through Streamlit.

## 🤖 Machine Learning Models

The project explores the following algorithms:

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- Extra Trees Regressor
- Hist Gradient Boosting Regressor

**Evaluation Metrics:**

- MAE – Mean Absolute Error
- RMSE – Root Mean Squared Error
- R² Score – Coefficient of Determination

## 📊 Dashboard Features

- Demand forecasting overview
- Daily demand analysis
- Monthly demand trends
- Product demand analysis
- Actual vs Predicted demand comparison
- Model performance comparison
- Interactive visualizations

## 🏗️ Project Structure

```text
Predictive_Demand_Forecasting/
│
├── app.py
│
├── data/
│   ├── transactions_1600.csv
│   ├── cleaned_daily_demand.csv
│   └── model_ready_dataset.csv
│
├── notebooks/
│   └── Data analysis and experimentation
│
├── models/
│   └── best_demand_model.pkl
│
├── outputs/
│   ├── model_comparison.csv
│   ├── baseline_comparison.csv
│   ├── demand_predictions.csv
│   └── visualization files
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 🚀 Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/gokavarapu-Nikhitha/Predective_demand_forecasting_project.git
```

### Step 2: Navigate to the Project Folder

```bash
cd Predective_demand_forecasting_project
```

### Step 3: Create a Virtual Environment

```bash
python3 -m venv .venv
```

### Step 4: Activate the Virtual Environment

```bash
source .venv/bin/activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Streamlit Application

```bash
streamlit run app.py
```

## 📈 Expected Business Benefits

- Improved demand visibility.
- Better inventory planning.
- Reduced risk of overstocking.
- Reduced risk of stockouts.
- Data-driven business decisions.
- Improved understanding of customer demand patterns.

## 🔮 Future Enhancements

- Integrate real-time sales data through APIs.
- Explore advanced forecasting algorithms.
- Develop product-level demand forecasting.
- Add automated inventory recommendations.
- Deploy the application using Streamlit Community Cloud.
- Integrate automated model retraining.

## 👩‍💻 Author

**Nikhitha Gokavarapu**

Computer Science and Engineering Graduate

Specialization: Data Science and Big Data Analytics

GitHub: https://github.com/gokavarapu-Nikhitha

---

⭐ If you find this project interesting, feel free to explore the repository!