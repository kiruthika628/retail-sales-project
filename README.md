# 🛒 Real-world Data Project – Retail Sales Analysis

> Domain: **Retail** | Task: End-to-end Data Analysis + Revenue Prediction

---

## 📁 Project Structure

```
retail_sales_project/
│
├── data/
│   ├── generate_data.py        ← generates synthetic retail dataset
│   └── retail_sales_data.csv   ← generated 1,000-row dataset
│
├── src/
│   └── analysis.py             ← full EDA + ML pipeline
│
├── outputs/
│   ├── 01_dashboard.png        ← main KPI & visual dashboard
│   ├── 02_heatmap_quarterly.png← correlation + quarterly breakdown
│   └── 03_model_results.png    ← ML model performance charts
│
├── requirements.txt
└── README.md
```

---

## 📊 Dataset Features

| Column | Description |
|---|---|
| Order_ID | Unique order identifier |
| Date | Order date (2023) |
| Category | Product category (Electronics, Clothing, etc.) |
| Region | Sales region (North/South/East/West) |
| Customer_Age | Age of customer |
| Gender | Male / Female |
| Quantity | Units ordered |
| Unit_Price | Price per unit (₹) |
| Discount_Percent | Discount applied (0–20%) |
| Payment_Method | Credit Card / Cash / UPI / Debit Card |
| Customer_Rating | Rating out of 5 |
| Revenue | Final revenue after discount |
| Month / Quarter | Time features |

---

## 🔍 Analysis Performed

### 1. Data Loading & Cleaning
- Loaded 1,000 rows × 15 columns
- Verified zero missing values
- Descriptive statistics computed

### 2. Exploratory Data Analysis (EDA)
- Revenue by Category (horizontal bar chart)
- Monthly Revenue Trend (line chart with fill)
- Revenue by Region (donut pie chart)
- Orders by Payment Method (bar chart)
- Customer Rating Distribution (histogram)
- Customer Age vs Revenue (scatter plot)
- Discount Impact on Revenue (bar chart)
- Correlation Heatmap
- Quarterly Revenue Breakdown by Category

### 3. Prediction – Revenue Forecasting
Three models trained and compared:

| Model | MAE | R² Score |
|---|---|---|
| Linear Regression | ~2,651 | 0.8657 |
| Random Forest | ~596 | 0.9900 |
| **Gradient Boosting** | **~353** | **0.9973** ✅ |

**Gradient Boosting** is the best model with R² = 0.9973.

Top features: `Quantity`, `Unit_Price`, `Discount_Percent`

---

## 📌 Key Findings

| Insight | Value |
|---|---|
| Total 2023 Revenue | ₹11.15M |
| Best Category | Clothing |
| Best Region | West |
| Top Payment Method | Cash |
| Best Revenue Month | January |
| Avg Customer Rating | 3.01 / 5 |
| Best ML Model | Gradient Boosting (R²=0.9973) |

---

## ▶️ How to Run

```bash
# Step 1 – Install dependencies
pip install -r requirements.txt

# Step 2 – Generate dataset
python data/generate_data.py

# Step 3 – Run full analysis
python src/analysis.py
```

Charts are saved in the `outputs/` folder.

---

## 🛠 Tech Stack
- **Python 3.x**
- **Pandas** – data manipulation
- **NumPy** – numerical operations
- **Matplotlib + Seaborn** – visualizations
- **scikit-learn** – ML models

---

*Project by Kiruthika | Real-world Data Project (Retail Domain)*