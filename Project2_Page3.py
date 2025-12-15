
#--------K Nearest Neabour-------

# 1) Libraries import
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
# 2) Data load
df = pd.read_csv("DMart_Sales_Data.csv")
print("Shape:", df.shape)
print(df.head())
print(df.dtypes)
# 3) Target create (HighProfit)
#  1 = Profit > 20% of Sales, else 0
df["HighProfit"] = (df["Profit"] > 0.2 * df["Sales"]).astype(int)
print("\nHighProfit value counts:")
print(df["HighProfit"].value_counts())
# 4) Feature selection
#    Simple numeric features: Sales, Discount, Profit
X = df[["Sales", "Discount", "Profit"]]
y = df["HighProfit"]
# 5) Train–test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
# 6) Scaling (very important for KNN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
# 7) KNN model train (k=5)
knn = KNeighborsClassifier(n_neighbors=5, metric="minkowski", p=2)
knn.fit(X_train_scaled, y_train)
# 8) Predictions & evaluation
y_pred = knn.predict(X_test_scaled)
print("\nKNN Accuracy:", accuracy_score(y_test, y_pred))
print("\nKNN Classification report:")
print(classification_report(y_test, y_pred))
print("\nKNN Confusion matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)
# 9) Confusion matrix heatmap
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=["Pred 0 (Low)", "Pred 1 (High)"],
    yticklabels=["Actual 0 (Low)", "Actual 1 (High)"]
)
plt.title("Confusion Matrix - KNN (HighProfit)")
plt.xlabel("Predicted label")
plt.ylabel("Actual label")
plt.tight_layout()
plt.show()
# 10) K value vs accuracy (optional graph)
k_values = range(1, 21)
acc_scores = []

for k in k_values:
    temp_knn = KNeighborsClassifier(n_neighbors=k)
    temp_knn.fit(X_train_scaled, y_train)
    y_temp_pred = temp_knn.predict(X_test_scaled)
    acc_scores.append(accuracy_score(y_test, y_temp_pred))
    
plt.figure(figsize=(8, 5))
plt.plot(k_values, acc_scores, marker="o")
plt.xticks(k_values)
plt.xlabel("Number of Neighbors (k)")
plt.ylabel("Accuracy")
plt.title("K vs Accuracy - KNN (HighProfit)")
plt.grid(True)
plt.tight_layout()
plt.show()
