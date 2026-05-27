import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# =========================
# 1. Carregar dados
# =========================
df = pd.read_csv("credito.csv")

# =========================
# 2. Separar features
# =========================
if "Target" in df.columns:
    df_features = df.drop(columns=["Target"])
else:
    df_features = df.copy()

# =========================
# 3. Converter categóricos
# =========================
df_encoded = pd.get_dummies(df_features)

# =========================
# 4. Normalizar
# =========================
scaler = StandardScaler()
X = scaler.fit_transform(df_encoded)

# =========================
# 5. Encontrar melhor K (cotovelo + silhouette)
# =========================
inertia = []
silhouette = []
K_range = range(2, 10)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    inertia.append(kmeans.inertia_)
    silhouette.append(silhouette_score(X, labels))

# gráfico cotovelo
plt.figure()
plt.plot(K_range, inertia, marker='o')
plt.title("Método do Cotovelo")
plt.xlabel("Número de clusters")
plt.ylabel("Inertia")
plt.savefig("cotovelo.png")

# gráfico silhouette
plt.figure()
plt.plot(K_range, silhouette, marker='o')
plt.title("Silhouette Score")
plt.xlabel("Número de clusters")
plt.ylabel("Score")
plt.savefig("silhouette.png")

# =========================
# 6. Escolher melhor K
# =========================
best_k = K_range[silhouette.index(max(silhouette))]
print(f"Melhor número de clusters: {best_k}")

# =========================
# 7. Treinar modelo final
# =========================
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X)

# =========================
# 8. Análise dos grupos
# =========================
print("\nQuantidade por cluster:")
print(df["Cluster"].value_counts())

print("\nMédia por cluster:")
print(df.groupby("Cluster").mean(numeric_only=True))

# =========================
# 9. Renda média (ajuste nome se necessário)
# =========================
# tente encontrar coluna de renda automaticamente
possible_income_cols = [col for col in df.columns if "income" in col.lower() or "renda" in col.lower()]

if possible_income_cols:
    income_col = possible_income_cols[0]
    print(f"\nRenda média por cluster ({income_col}):")
    print(df.groupby("Cluster")[income_col].mean())
else:
    print("\nColuna de renda não encontrada automaticamente.")

# =========================
# 10. Salvar resultado
# =========================
df.to_csv("resultado_clusters.csv", index=False)

print("\nArquivos gerados:")
print("- cotovelo.png")
print("- silhouette.png")
print("- resultado_clusters.csv")