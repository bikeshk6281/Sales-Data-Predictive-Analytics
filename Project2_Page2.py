
#---- Applying PolyNomial Regression -----

#1. Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
#2. Load dataset
df = pd.read_csv("DMart_Sales_Data.csv")
#3. Defined Independent (X) and Dependent (Y)
X = df[['Sales']]
y = df['Profit']
#4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# 5. Convert X into Polynomial Features (degree 2)
poly = PolynomialFeatures(degree=2)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)
#6. Train Polynomial Regression Model
model = LinearRegression()
model.fit(X_train_poly, y_train)

#7. Prediction
y_pred = model.predict(X_test_poly)
#8. Evaluation
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
print("Polynomial Regression Results")
print("R2 Score:", r2)
print("RMSE:", rmse)
#9. Graph (Smooth Polynomial Curve)
X_sorted = X_test.sort_values(by='Sales')
X_sorted_poly = poly.transform(X_sorted)
y_sorted_pred = model.predict(X_sorted_poly)
plt.figure()
plt.scatter(X_test, y_test)
plt.plot(X_sorted, y_sorted_pred)
plt.xlabel("Sales")
plt.ylabel("Profit")
plt.title("Polynomial Regression (Degree 2): Sales vs Profit")
plt.show()
