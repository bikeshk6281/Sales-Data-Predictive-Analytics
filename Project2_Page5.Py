#-------K Means Clustring-----
# 1) Libraries import

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


# 2) Data load

df = pd.read_csv("DMart_Sales_Data.csv")

print("Shape:", df.shape)
print(df.head())
print(df.dtypes)


# 3) Numeric feature selection
#    Sales, Discount, Profit

X = df[["Sales", "Discount", "Profit"]]


# 4) Scaling (important for K-Means)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# 5) Elbow method to choose K

inertia_vals = []
K_range = range(1, 11)

for k in K_range:
    km = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )
    km.fit(X_scaled)
    inertia_vals.append(km.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(K_range, inertia_vals, marker="o")
plt.xticks(K_range)
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia (Within-Cluster SSE)")
plt.title("Elbow Method for Optimal k")
plt.grid(True)
plt.tight_layout()
plt.show()


# 6) Final K-Means model (example: k = 3)
#    (Elbow graph dekhkar k badal sakta hai)

k_final = 3
kmeans = KMeans(
    n_clusters=k_final,
    random_state=42,
    n_init=10
)
clusters = kmeans.fit_predict(X_scaled)

# Cluster labels ko original dataframe me add
df["Cluster"] = clusters

print("\nCluster counts:")
print(df["Cluster"].value_counts())
print("\nCluster centers (scaled space):")
print(kmeans.cluster_centers_)


# 7) 2D cluster plot (Sales vs Profit)

plt.figure(figsize=(8, 6))
sns.scatterplot(
    x=df["Sales"],
    y=df["Profit"],
    hue=df["Cluster"],
    palette="Set1",
    alpha=0.7
)
plt.title("K-Means Clusters (k = 3) on Sales vs Profit")
plt.xlabel("Sales")
plt.ylabel("Profit")
plt.legend(title="Cluster")
plt.tight_layout()
plt.show()

# 8) Optional: average stats per cluster

cluster_summary = df.groupby("Cluster")[["Sales", "Discount", "Profit"]].mean()
print("\nCluster-wise average values:")
print(cluster_summary)
