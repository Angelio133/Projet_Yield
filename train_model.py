import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
import joblib

# 1. Chargement du fichier
df = pd.read_csv("yield_df.csv") 

# Nettoyage de l'index dupliqué
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])

# 2. Encodage des variables textuelles (Area et Item) -> INDISPENSABLE
# pd.get_dummies va transformer le texte en colonnes de 0 et de 1
df_encoded = pd.get_dummies(df, columns=['Area', 'Item'], drop_first=True)

# Définition de la cible et des features
colonne_cible = "hg/ha_yield"
X = df_encoded.drop(columns=[colonne_cible])
y = df_encoded[colonne_cible]

# Sauvegarde de la liste exacte des colonnes après encodage pour l'interface app.py
features_columns = X.columns.tolist()
joblib.dump(features_columns, "features_columns.pkl")

# Séparation Train/Test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Scaling (Mise à l'échelle sur toutes les colonnes encodées)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Entraînement de l'ANN avec des paramètres ajustés pour ton dataset
print("Entraînement de l'ANN avec encodage en cours...")
best_model = MLPRegressor(
    hidden_layer_sizes=(128, 64, 32), # Réseau plus profond pour capter l'encodage
    activation='relu',
    solver='adam',
    max_iter=1000,          # On lui laisse plus de temps pour converger
    early_stopping=True,    # Anti-overfitting
    learning_rate_init=0.01,
    random_state=42
)
best_model.fit(X_train_scaled, y_train)

# Vérification des nouveaux scores
train_score = best_model.score(X_train_scaled, y_train)
test_score = best_model.score(X_test_scaled, y_test)
print(f"\nModèle entraîné avec succès !")
print(f"Nouveau Score R² sur le Train : {train_score:.3f}")
print(f"Nouveau Score R² sur le Test  : {test_score:.3f}")

# 5. Sauvegarde des assets mis à jour
joblib.dump(best_model, "model_yield.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nFichiers 'model_yield.pkl', 'scaler.pkl' et 'features_columns.pkl' synchronisés !")