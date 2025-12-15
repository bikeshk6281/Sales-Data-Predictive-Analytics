
#------Implemented Logestic Regression--------

#Import Library

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)

#load Dataset
df = pd.read_csv("DMart_Sales_Data.csv")

print("Shape:", df.shape)
print(df.head())
print(df.dtypes)

#3) Target create (HighProfit)
#1 = Profit > 20% of Sales, else 0
df["HighProfit"] = (df["Profit"] > 0.2 * df["Sales"]).astype(int)

print("\nHighProfit value counts:")
print(df["HighProfit"].value_counts())


#4) Feature selection
#Simple numeric features: Sales, Discount, Profit

X = df[["Sales", "Discount", "Profit"]]
y = df["HighProfit"]

#5) Train–test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

#6) Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#7) Logistic Regression model train

log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_scaled, y_train)


#8) Predictions & evaluation

y_pred = log_reg.predict(X_test_scaled)
y_proba = log_reg.predict_proba(X_test_scaled)[:, 1]

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification report:")
print(classification_report(y_test, y_pred))

print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred))


# 9)Plot 1: Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Predicted 0 (Low)", "Predicted 1 (High)"],
    yticklabels=["Actual 0 (Low)", "Actual 1 (High)"]
)
plt.title("Confusion Matrix - Logistic Regression (HighProfit)")
plt.xlabel("Predicted label")
plt.ylabel("Actual label")
plt.tight_layout()
plt.show()


#10)Plot 2: ROC Curve

fpr, tpr, thresholds = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Logistic Regression (HighProfit)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()
