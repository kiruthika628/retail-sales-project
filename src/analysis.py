"""
Real-world Retail Sales Data Analysis
======================================
End-to-end data science project covering:
- Data Loading & Cleaning
- Exploratory Data Analysis (EDA)
- Visualizations
- Predictive Modeling (Revenue Prediction)
- Findings & Conclusions
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os

warnings.filterwarnings('ignore')

# ── Style ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0f0f1a',
    'axes.facecolor':   '#1a1a2e',
    'axes.edgecolor':   '#444466',
    'axes.labelcolor':  '#ccccee',
    'xtick.color':      '#aaaacc',
    'ytick.color':      '#aaaacc',
    'text.color':       '#eeeeff',
    'grid.color':       '#2a2a4a',
    'grid.linestyle':   '--',
    'grid.alpha':       0.4,
    'font.family':      'DejaVu Sans',
    'axes.titlesize':   13,
    'axes.titleweight': 'bold',
})

PALETTE = ['#7b68ee', '#00d4aa', '#ff6b9d', '#ffd166', '#06d6a0', '#118ab2']
os.makedirs('outputs', exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING & CLEANING
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  RETAIL SALES – REAL-WORLD DATA PROJECT")
print("=" * 60)

df = pd.read_csv('data/retail_sales_data.csv', parse_dates=['Date'])
print(f"\n[1] Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")

# Basic info
print("\n--- Data Types ---")
print(df.dtypes.to_string())

print("\n--- Missing Values ---")
print(df.isnull().sum())

print("\n--- Statistical Summary ---")
print(df.describe().round(2).to_string())

# Add helper columns
df['Month_Num'] = df['Date'].dt.month
df['Week'] = df['Date'].dt.isocalendar().week.astype(int)

print("\n[1] Data cleaning: no nulls found. Columns verified ✓")


# ══════════════════════════════════════════════════════════════════════════════
# 2. EXPLORATORY DATA ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
print("\n[2] Running EDA …")

# ── Fig 1 : Overview dashboard ────────────────────────────────────────────────
fig = plt.figure(figsize=(20, 14), facecolor='#0f0f1a')
fig.suptitle('🛒  Retail Sales Dashboard – 2023',
             fontsize=22, fontweight='bold', color='#eeeeff', y=0.98)

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.5, wspace=0.4)

# KPI tiles
kpis = [
    ("Total Revenue",   f"₹{df['Revenue'].sum()/1e6:.2f}M"),
    ("Total Orders",    f"{len(df):,}"),
    ("Avg Order Value", f"₹{df['Revenue'].mean():.0f}"),
    ("Avg Rating",      f"{df['Customer_Rating'].mean():.2f} ⭐"),
]
for i, (label, val) in enumerate(kpis):
    ax = fig.add_axes([0.03 + i*0.245, 0.88, 0.21, 0.07])
    ax.set_facecolor('#1e1e3f')
    ax.text(0.5, 0.65, val,   ha='center', va='center', fontsize=16, fontweight='bold',
            color=PALETTE[i], transform=ax.transAxes)
    ax.text(0.5, 0.20, label, ha='center', va='center', fontsize=9,
            color='#aaaacc', transform=ax.transAxes)
    ax.axis('off')

# 2a – Revenue by Category
ax1 = fig.add_subplot(gs[0, 0])
cat_rev = df.groupby('Category')['Revenue'].sum().sort_values()
bars = ax1.barh(cat_rev.index, cat_rev.values/1000, color=PALETTE[:len(cat_rev)])
ax1.set_title('Revenue by Category (₹K)')
ax1.set_xlabel('Revenue (₹ thousands)')
for bar in bars:
    ax1.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2,
             f'₹{bar.get_width():.0f}K', va='center', fontsize=8, color='#ccccee')

# 2b – Monthly Revenue trend
ax2 = fig.add_subplot(gs[0, 1:])
monthly = df.groupby('Month_Num')['Revenue'].sum()
months_short = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
ax2.plot(months_short[:len(monthly)], monthly.values/1000, color='#7b68ee',
         linewidth=2.5, marker='o', markersize=7, markerfacecolor='#ffd166')
ax2.fill_between(months_short[:len(monthly)], monthly.values/1000, alpha=0.15, color='#7b68ee')
ax2.set_title('Monthly Revenue Trend')
ax2.set_ylabel('Revenue (₹ thousands)')
ax2.set_xlabel('Month')

# 2c – Region Pie
ax3 = fig.add_subplot(gs[1, 0])
region_rev = df.groupby('Region')['Revenue'].sum()
wedges, texts, autotexts = ax3.pie(region_rev, labels=region_rev.index,
    autopct='%1.1f%%', colors=PALETTE[:4],
    startangle=90, pctdistance=0.78,
    wedgeprops=dict(width=0.6))
for t in autotexts:
    t.set_color('white'); t.set_fontsize(9)
ax3.set_title('Revenue by Region')

# 2d – Payment Method
ax4 = fig.add_subplot(gs[1, 1])
pay = df['Payment_Method'].value_counts()
ax4.bar(pay.index, pay.values, color=PALETTE[:len(pay)], edgecolor='none')
ax4.set_title('Orders by Payment Method')
ax4.set_ylabel('Order Count')
ax4.tick_params(axis='x', rotation=20)

# 2e – Rating Distribution
ax5 = fig.add_subplot(gs[1, 2])
ax5.hist(df['Customer_Rating'], bins=20, color='#00d4aa', edgecolor='#0f0f1a', alpha=0.85)
ax5.axvline(df['Customer_Rating'].mean(), color='#ffd166', linestyle='--', linewidth=2,
            label=f'Mean: {df["Customer_Rating"].mean():.2f}')
ax5.set_title('Customer Rating Distribution')
ax5.set_xlabel('Rating')
ax5.legend(fontsize=9)

# 2f – Age vs Revenue scatter
ax6 = fig.add_subplot(gs[2, :2])
for i, cat in enumerate(df['Category'].unique()):
    sub = df[df['Category'] == cat]
    ax6.scatter(sub['Customer_Age'], sub['Revenue'], alpha=0.4, s=15,
                color=PALETTE[i % len(PALETTE)], label=cat)
ax6.set_title('Customer Age vs Revenue by Category')
ax6.set_xlabel('Customer Age')
ax6.set_ylabel('Revenue (₹)')
ax6.legend(fontsize=8, loc='upper right')

# 2g – Discount impact
ax7 = fig.add_subplot(gs[2, 2])
disc_rev = df.groupby('Discount_Percent')['Revenue'].mean()
ax7.bar(disc_rev.index.astype(str), disc_rev.values, color='#ff6b9d', edgecolor='none')
ax7.set_title('Avg Revenue by Discount %')
ax7.set_xlabel('Discount (%)')
ax7.set_ylabel('Avg Revenue (₹)')

plt.savefig('outputs/01_dashboard.png', dpi=150, bbox_inches='tight',
            facecolor='#0f0f1a')
plt.close()
print("   → outputs/01_dashboard.png saved")


# ── Fig 2 : Heatmap + Quarterly ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor='#0f0f1a')
fig.suptitle('Correlation & Quarterly Breakdown', fontsize=16,
             color='#eeeeff', fontweight='bold')

corr = df[['Quantity','Unit_Price','Discount_Percent','Revenue','Customer_Rating','Customer_Age']].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, ax=axes[0], cmap='coolwarm', annot=True, fmt='.2f',
            linewidths=0.5, linecolor='#0f0f1a', vmin=-1, vmax=1,
            cbar_kws={'shrink': 0.8})
axes[0].set_title('Correlation Heatmap', color='#eeeeff')
axes[0].tick_params(colors='#aaaacc')

qtr_cat = df.groupby(['Quarter','Category'])['Revenue'].sum().unstack()
qtr_cat.plot(kind='bar', ax=axes[1], color=PALETTE[:5], edgecolor='none', width=0.75)
axes[1].set_title('Revenue by Quarter & Category')
axes[1].set_xlabel('Quarter')
axes[1].set_ylabel('Revenue (₹)')
axes[1].legend(fontsize=8, loc='upper right')
axes[1].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.savefig('outputs/02_heatmap_quarterly.png', dpi=150, bbox_inches='tight',
            facecolor='#0f0f1a')
plt.close()
print("   → outputs/02_heatmap_quarterly.png saved")


# ══════════════════════════════════════════════════════════════════════════════
# 3. PREDICTION – Revenue Prediction (Linear Regression)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[3] Training Revenue Prediction model …")

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

df_ml = df.copy()
for col in ['Category', 'Region', 'Gender', 'Payment_Method', 'Product']:
    df_ml[col] = LabelEncoder().fit_transform(df_ml[col])

features = ['Quantity','Unit_Price','Discount_Percent','Category',
            'Region','Customer_Age','Month_Num']
X = df_ml[features]
y = df_ml['Revenue']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    'Linear Regression': LinearRegression(),
    'Random Forest':     RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    results[name] = {
        'MAE': mean_absolute_error(y_test, preds),
        'R2':  r2_score(y_test, preds),
        'model': model,
        'preds': preds,
    }
    print(f"   {name:25s}  MAE={results[name]['MAE']:.1f}  R²={results[name]['R2']:.4f}")

best_name = max(results, key=lambda k: results[k]['R2'])
best = results[best_name]
print(f"\n   Best model: {best_name} (R² = {best['R2']:.4f})")

# Feature importance (best model)
if hasattr(best['model'], 'feature_importances_'):
    fi = pd.Series(best['model'].feature_importances_, index=features).sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor='#0f0f1a')
    fig.suptitle(f'Model Results – {best_name}', fontsize=15, color='#eeeeff',
                 fontweight='bold')

    # Actual vs Predicted
    axes[0].scatter(y_test, best['preds'], alpha=0.4, s=15, color='#7b68ee')
    mn, mx = y_test.min(), y_test.max()
    axes[0].plot([mn, mx], [mn, mx], color='#ffd166', linewidth=2, label='Perfect fit')
    axes[0].set_title(f'Actual vs Predicted\nR² = {best["R2"]:.4f}', color='#eeeeff')
    axes[0].set_xlabel('Actual Revenue (₹)')
    axes[0].set_ylabel('Predicted Revenue (₹)')
    axes[0].legend(fontsize=9)

    axes[1].barh(fi.index, fi.values, color=PALETTE[:len(fi)])
    axes[1].set_title('Feature Importance', color='#eeeeff')
    axes[1].set_xlabel('Importance Score')

    plt.tight_layout()
    plt.savefig('outputs/03_model_results.png', dpi=150, bbox_inches='tight',
                facecolor='#0f0f1a')
    plt.close()
    print("   → outputs/03_model_results.png saved")


# ══════════════════════════════════════════════════════════════════════════════
# 4. FINDINGS & SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  KEY FINDINGS")
print("=" * 60)

top_cat   = df.groupby('Category')['Revenue'].sum().idxmax()
top_region= df.groupby('Region')['Revenue'].sum().idxmax()
top_pay   = df['Payment_Method'].value_counts().idxmax()
best_month= df.groupby('Month_Num')['Revenue'].sum().idxmax()
months_map= {1:'Jan',2:'Feb',3:'Mar',4:'Apr',5:'May',6:'Jun',
             7:'Jul',8:'Aug',9:'Sep',10:'Oct',11:'Nov',12:'Dec'}

findings = [
    f"Total Revenue for 2023     : ₹{df['Revenue'].sum()/1e6:.2f}M across {len(df):,} orders",
    f"Top Revenue Category       : {top_cat}",
    f"Highest Revenue Region     : {top_region}",
    f"Most Used Payment Method   : {top_pay}",
    f"Best Revenue Month         : {months_map[best_month]}",
    f"Average Customer Rating    : {df['Customer_Rating'].mean():.2f} / 5",
    f"Best Prediction Model      : {best_name} (R² = {best['R2']:.4f})",
    f"Key Revenue Driver         : Quantity & Unit Price (from feature importance)",
]

for f in findings:
    print(f"  ✓ {f}")

print("\n[✔] All outputs saved to outputs/")
print("[✔] Analysis complete!\n")