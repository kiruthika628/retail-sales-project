import pandas as pd
import numpy as np

np.random.seed(42)
n = 1000

categories = ['Electronics', 'Clothing', 'Food & Beverage', 'Home & Living', 'Sports']
regions = ['North', 'South', 'East', 'West']
payment = ['Credit Card', 'Cash', 'UPI', 'Debit Card']

dates = pd.date_range(start='2023-01-01', end='2023-12-31', periods=n)

data = {
    'Order_ID': [f'ORD{str(i).zfill(4)}' for i in range(1, n+1)],
    'Date': dates,
    'Category': np.random.choice(categories, n),
    'Product': np.random.choice(['Product_A','Product_B','Product_C','Product_D','Product_E'], n),
    'Region': np.random.choice(regions, n),
    'Customer_Age': np.random.randint(18, 65, n),
    'Gender': np.random.choice(['Male', 'Female'], n),
    'Quantity': np.random.randint(1, 10, n),
    'Unit_Price': np.round(np.random.uniform(50, 5000, n), 2),
    'Discount_Percent': np.random.choice([0, 5, 10, 15, 20], n),
    'Payment_Method': np.random.choice(payment, n),
    'Customer_Rating': np.round(np.random.uniform(1, 5, n), 1),
}

df = pd.DataFrame(data)
df['Revenue'] = np.round(df['Quantity'] * df['Unit_Price'] * (1 - df['Discount_Percent']/100), 2)
df['Month'] = df['Date'].dt.month_name()
df['Quarter'] = df['Date'].dt.quarter.apply(lambda x: f'Q{x}')

df.to_csv('data/retail_sales_data.csv', index=False)
print(f"Dataset created: {df.shape[0]} rows x {df.shape[1]} cols")