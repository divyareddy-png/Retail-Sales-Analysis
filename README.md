# Retail Sales Analysis and Prediction

## Project Overview
This project analyzes real-world retail sales data to understand sales trends, customer purchasing patterns, top-selling products, and country-wise revenue. It also uses machine learning to predict daily sales revenue.

## Dataset
- Dataset: Online Retail Dataset
- Source: UCI Machine Learning Repository
- Original records: 541,909
- Columns include InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, and Country.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Excel

## Project Workflow

### 1. Data Cleaning
- Removed duplicate records.
- Handled missing values in important columns.
- Removed cancelled transactions.
- Removed invalid quantities and prices.
- Created a Revenue column.

### 2. Exploratory Data Analysis
Analyzed:
- Daily sales trends
- Top 10 products
- Top 10 countries
- Monthly sales
- Weekday sales patterns

### 3. Machine Learning
Implemented two models:
- Linear Regression
- Random Forest Regression

Models were evaluated using:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

### 4. Model Evaluation
Generated prediction results and compared both models. Model performance is documented in the final report and model comparison CSV.

## Project Structure

```text
Retail-Sales-Analysis/
├── data/
├── output/
├── src/
│   └── eda_analysis.py
├── visualizations/
├── README.md
└── requirements.txt
```

## How to Run

1. Clone or download this repository.
2. Install the required Python packages:

```bash
pip install -r requirements.txt
```

3. Place the Online Retail Excel dataset inside the `data` folder.
4. Run the project:

```bash
python src/eda_analysis.py
```

## Outputs
The project generates:
- Cleaned retail dataset
- Daily sales summary
- Prediction dataset
- Model predictions
- Model comparison
- Feature importance
- Visualizations
- Final retail sales analysis report

## Conclusion
This project demonstrates data cleaning, exploratory data analysis, visualization, and machine learning using a real-world retail dataset. It provides insights into retail sales performance and explores daily sales prediction.

**Project Category:** Data Analysis and Machine Learning