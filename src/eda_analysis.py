
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create project folders
OUTPUT_FOLDER = "output"
VISUALIZATION_FOLDER = "visualizations"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(VISUALIZATION_FOLDER, exist_ok=True)

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_excel("data/Online Retail.xlsx")

print("\n========== ORIGINAL DATASET ==========")
print(df.head())
print("\nDataset Shape:", df.shape)
df.info()

# ==========================================
# 2. DATA CLEANING
# ==========================================

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

df = df.drop_duplicates()

df = df.dropna(
    subset=["InvoiceNo", "StockCode", "Quantity",
            "InvoiceDate", "UnitPrice"]
)

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

df = df[
    ~df["InvoiceNo"].astype(str).str.startswith("C")
]

df = df[
    (df["Quantity"] > 0) &
    (df["UnitPrice"] > 0)
]

df["Revenue"] = df["Quantity"] * df["UnitPrice"]

df.to_csv(
    os.path.join(OUTPUT_FOLDER, "cleaned_retail_data.csv"),
    index=False
)

print("\n========== CLEANED DATASET ==========")
print(df.head())
print("\nCleaned Dataset Shape:", df.shape)

# ==========================================
# 3. DAILY SALES ANALYSIS
# ==========================================

df["Date"] = df["InvoiceDate"].dt.date

daily_sales = df.groupby("Date").agg(
    Total_Revenue=("Revenue", "sum"),
    Total_Quantity=("Quantity", "sum"),
    Total_Orders=("InvoiceNo", "nunique")
).reset_index()

daily_sales.to_csv(
    os.path.join(OUTPUT_FOLDER, "daily_sales.csv"),
    index=False
)

print("\n========== DAILY SALES ANALYSIS ==========")
print(daily_sales.head())

print("\nTotal Days:", len(daily_sales))
print("Total Revenue:", round(df["Revenue"].sum(), 2))
print("Total Orders:", df["InvoiceNo"].nunique())

print("\nDaily sales data saved successfully!")

# ==========================================
# 4. DAILY SALES TREND VISUALIZATION
# ==========================================

daily_sales["Date"] = pd.to_datetime(daily_sales["Date"])

plt.figure(figsize=(14, 6))

plt.plot(
    daily_sales["Date"],
    daily_sales["Total_Revenue"],
    label="Daily Revenue"
)

plt.title("Daily Retail Sales Trend")
plt.xlabel("Date")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "visualizations/daily_sales_trend.png"
)

plt.close()

print("\nDaily sales trend graph saved successfully!")

# ==========================================
# 5. TOP 10 BEST-SELLING PRODUCTS
# ==========================================

product_sales = df.groupby("Description")["Quantity"].sum()

top_products = product_sales.sort_values(
    ascending=False
).head(10)

print("\n========== TOP 10 BEST-SELLING PRODUCTS ==========")
print(top_products)

plt.figure(figsize=(12, 6))

sns.barplot(
    x=top_products.values,
    y=top_products.index
)

plt.title("Top 10 Best-Selling Products")
plt.xlabel("Total Quantity Sold")
plt.ylabel("Product Name")

plt.tight_layout()

plt.savefig("visualizations/top_10_products.png")

plt.close()

print("\nTop 10 products graph saved successfully!")

# ==========================================
# 6. COUNTRY-WISE SALES ANALYSIS
# ==========================================

country_sales = df.groupby("Country")["Revenue"].sum()

top_countries = country_sales.sort_values(
    ascending=False
).head(10)

print("\n========== TOP 10 COUNTRIES BY REVENUE ==========")
print(top_countries)

plt.figure(figsize=(12, 6))

sns.barplot(
    x=top_countries.values,
    y=top_countries.index
)

plt.title("Top 10 Countries by Retail Revenue")
plt.xlabel("Total Revenue")
plt.ylabel("Country")

plt.tight_layout()

plt.savefig("visualizations/top_10_countries.png")

plt.close()

print("\nCountry-wise sales graph saved successfully!")

# ==========================================
# 7. MONTHLY SALES ANALYSIS
# ==========================================

df["Month"] = df["InvoiceDate"].dt.to_period("M").astype(str)

monthly_sales = df.groupby("Month")["Revenue"].sum().reset_index()

print("\n========== MONTHLY SALES ==========")
print(monthly_sales)

plt.figure(figsize=(12, 6))

sns.barplot(
    data=monthly_sales,
    x="Month",
    y="Revenue"
)

plt.title("Monthly Retail Revenue")
plt.xlabel("Month")
plt.ylabel("Total Revenue")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("visualizations/monthly_sales.png")

plt.close()

print("\nMonthly sales graph saved successfully!")

# ==========================================
# 8. SALES BY DAY OF THE WEEK
# ==========================================

df["Day"] = df["InvoiceDate"].dt.day_name()

day_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

weekday_sales = df.groupby("Day")["Revenue"].sum()

weekday_sales = weekday_sales.reindex(day_order)

print("\n========== SALES BY DAY OF THE WEEK ==========")
print(weekday_sales)

plt.figure(figsize=(10, 6))

sns.barplot(
    x=weekday_sales.index,
    y=weekday_sales.values
)

plt.title("Retail Revenue by Day of the Week")
plt.xlabel("Day")
plt.ylabel("Total Revenue")
plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig("visualizations/weekday_sales.png")

plt.close()

print("\nWeekday sales graph saved successfully!")

# ==========================================
# 9. PREPARE DATA FOR SALES PREDICTION
# ==========================================
print("\n========== PREPARING PREDICTION DATA ==========")

# Convert date column
daily_sales["Date"] = pd.to_datetime(daily_sales["Date"])

# Create a complete calendar date range
all_dates = pd.date_range(
    start=daily_sales["Date"].min(),
    end=daily_sales["Date"].max(),
    freq="D"
)

# Include missing dates and fill sales with zero
daily_sales = (
    daily_sales.set_index("Date")
    .reindex(all_dates, fill_value=0)
)

daily_sales.index.name = "Date"
daily_sales = daily_sales.reset_index()

# Create date-based features
daily_sales["Day"] = daily_sales["Date"].dt.day
daily_sales["Month"] = daily_sales["Date"].dt.month
daily_sales["Year"] = daily_sales["Date"].dt.year
daily_sales["DayOfWeek"] = daily_sales["Date"].dt.dayofweek
# Additional date-based features
daily_sales["Is_Weekend"] = (
    daily_sales["DayOfWeek"].isin([5, 6]).astype(int)
)

daily_sales["Quarter"] = daily_sales["Date"].dt.quarter

daily_sales["WeekOfYear"] = (
    daily_sales["Date"].dt.isocalendar().week.astype(int)
)
# Create actual calendar-day lag features
daily_sales["Previous_Day_Sales"] = (
    daily_sales["Total_Revenue"].shift(1)
)

daily_sales["Previous_Week_Sales"] = (
    daily_sales["Total_Revenue"].shift(7)
)

# Remove rows with missing lag values
prediction_data = daily_sales.dropna().copy()

# Save prediction dataset
prediction_data.to_csv(
    "output/prediction_dataset.csv",
    index=False
)

print("Prediction dataset created successfully!")
print("Total prediction records:", len(prediction_data))

# ==========================================
# 10. LINEAR REGRESSION SALES PREDICTION
# ==========================================

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("\n========== LINEAR REGRESSION MODEL ==========")

# Select input features
features = [
    "Day",
    "Month",
    "Year",
    "DayOfWeek",
    "Is_Weekend",
    "Quarter",
    "WeekOfYear",
    "Previous_Day_Sales",
    "Previous_Week_Sales"
]

X = prediction_data[features]
y = prediction_data["Total_Revenue"]

# Split data chronologically (80% training, 20% testing)
split_index = int(len(prediction_data) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict sales
y_pred = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nModel Training Completed!")
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

print("\n========== MODEL PERFORMANCE ==========")
print("Mean Absolute Error:", round(mae, 2))
print("Root Mean Squared Error:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# Save actual and predicted sales
results = pd.DataFrame({
    "Actual_Sales": y_test.values,
    "Predicted_Sales": y_pred
})

results.to_csv(
    "output/linear_regression_predictions.csv",
    index=False
)

print("\nPrediction results saved successfully!")

# ==========================================
# 11. ACTUAL VS PREDICTED SALES VISUALIZATION
# ==========================================

plt.figure(figsize=(14, 6))

plt.plot(
    range(len(y_test)),
    y_test.values,
    label="Actual Sales",
    marker="o"
)

plt.plot(
    range(len(y_pred)),
    y_pred,
    label="Predicted Sales",
    marker="x"
)

plt.title("Actual vs Predicted Retail Sales")
plt.xlabel("Testing Days")
plt.ylabel("Revenue")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "visualizations/actual_vs_predicted_sales.png"
)

plt.close()

print("\nActual vs Predicted Sales graph saved successfully!")

# ==========================================
# 12. RANDOM FOREST REGRESSION
# ==========================================

from sklearn.ensemble import RandomForestRegressor

print("\n========== RANDOM FOREST MODEL ==========")

# Create Random Forest model
rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    max_depth=10
)

# Train the model
rf_model.fit(X_train, y_train)

# Predict sales
rf_pred = rf_model.predict(X_test)

# Evaluate model
rf_mae = mean_absolute_error(y_test, rf_pred)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
rf_r2 = r2_score(y_test, rf_pred)

print("\nRandom Forest Training Completed!")
print("Mean Absolute Error:", round(rf_mae, 2))
print("Root Mean Squared Error:", round(rf_rmse, 2))
print("R2 Score:", round(rf_r2, 4))

# Save predictions
rf_results = pd.DataFrame({
    "Actual_Sales": y_test.values,
    "Predicted_Sales": rf_pred
})

rf_results.to_csv(
    "output/random_forest_predictions.csv",
    index=False
)

print("\nRandom Forest predictions saved successfully!")

# ==========================================
# 13. MACHINE LEARNING MODEL COMPARISON
# ==========================================

print("\n========== MODEL COMPARISON ==========")

comparison = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "MAE": [mae, rf_mae],
    "RMSE": [rmse, rf_rmse],
    "R2 Score": [r2, rf_r2]
})

print(comparison)

# Save comparison report
comparison.to_csv(
    "output/model_comparison.csv",
    index=False
)

# Compare MAE
plt.figure(figsize=(9, 5))

sns.barplot(
    data=comparison,
    x="Model",
    y="MAE"
)

plt.title("Model Comparison - Mean Absolute Error")
plt.ylabel("MAE (Lower is Better)")

plt.tight_layout()

plt.savefig(
    "visualizations/model_comparison.png"
)

plt.close()

print("\nModel comparison saved successfully!")
# ==========================================
# 14. RANDOM FOREST FEATURE IMPORTANCE
# ==========================================

print("\n========== FEATURE IMPORTANCE ==========")

feature_importance = pd.DataFrame({
    "Feature": features,
    "Importance": rf_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance)

# Save feature importance
feature_importance.to_csv(
    "output/feature_importance.csv",
    index=False
)

# Create visualization
plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_importance,
    x="Importance",
    y="Feature"
)

plt.title("Random Forest - Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")

plt.tight_layout()

plt.savefig(
    "visualizations/feature_importance.png"
)

plt.close()

print("\nFeature importance analysis saved successfully!")

# ==========================================
# 15. SAVE TRAINED MACHINE LEARNING MODELS
# ==========================================

import joblib

print("\n========== SAVING TRAINED MODELS ==========")

# Save Linear Regression model
joblib.dump(
    model,
    "output/linear_regression_model.pkl"
)

# Save Random Forest model
joblib.dump(
    rf_model,
    "output/random_forest_model.pkl"
)

print("Linear Regression model saved!")
print("Random Forest model saved!")
print("\nAll trained models saved successfully!")

# ==========================================
# 16. FINAL RETAIL SALES ANALYSIS REPORT
# ==========================================

print("\n========== GENERATING FINAL REPORT ==========")

report_path = "output/final_retail_sales_report.txt"

with open(report_path, "w", encoding="utf-8") as report:

    report.write("RETAIL SALES ANALYSIS AND PREDICTION REPORT\n")
    report.write("=" * 50 + "\n\n")

    report.write("1. DATASET INFORMATION\n")
    report.write(f"Original records: 541909\n")
    report.write(f"Cleaned records: {len(df)}\n")
    report.write(f"Total sales revenue: {df['Revenue'].sum():.2f}\n")
    report.write(f"Total orders: {df['InvoiceNo'].nunique()}\n\n")

    report.write("2. SALES ANALYSIS\n")
    report.write(f"Total sales days: {len(daily_sales)}\n")
    report.write(f"Average daily revenue: {daily_sales['Total_Revenue'].mean():.2f}\n\n")

    report.write("3. MACHINE LEARNING MODEL PERFORMANCE\n")
    report.write(f"Linear Regression MAE: {mae:.2f}\n")
    report.write(f"Linear Regression RMSE: {rmse:.2f}\n")
    report.write(f"Linear Regression R2 Score: {r2:.4f}\n\n")

    report.write(f"Random Forest MAE: {rf_mae:.2f}\n")
    report.write(f"Random Forest RMSE: {rf_rmse:.2f}\n")
    report.write(f"Random Forest R2 Score: {rf_r2:.4f}\n\n")

    report.write("4. TOP 5 COUNTRIES BY REVENUE\n")
    report.write(top_countries.head().to_string())
    report.write("\n\n")

    report.write("5. TOP 5 BEST-SELLING PRODUCTS\n")
    report.write(top_products.head().to_string())
    report.write("\n\n")

    report.write("6. CONCLUSION\n")
    report.write(
        "Retail sales data was cleaned, analyzed and visualized. "
        "Two machine learning models were trained and evaluated "
        "using chronological training and testing data.\n"
    )

print("Final report generated successfully!")
print("Report location:", report_path)
