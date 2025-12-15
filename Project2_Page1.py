
#----------Data Preprocessing-----

#1. Imported required library
import pandas as pd
#2. Loaded the dataset
df = pd.read_csv("DMart_Sales_Data.csv")
#3. View first 5 rows
print(df.head())
#4. Dataset information
print(df.info())
#5. Statistical summary of numerical columns
print(df.describe())
#6. Convert Order Date column to datetime format
df['Order Date'] = pd.to_datetime(df['Order Date'])
#7. Check duplicate rows
print("Duplicate Rows:", df.duplicated().sum())
#8. Removed duplicates (if any)
df = df.drop_duplicates()
#9. Column Names Insted of Space used underscore
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
#10. Identify categorical columns
categorical_cols = df.select_dtypes(include='object').columns
print("Categorical Columns:", categorical_cols)
#11. Identifying  numerical columns
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns
print("Numerical Columns:", numerical_cols)
#12. Feature Engineering - Profit Margin
df['profit_margin'] = df['profit'] / df['sales']
#13. final Output
print(df.head())
print(df.info())
