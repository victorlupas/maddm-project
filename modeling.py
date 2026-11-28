"""
Obiectiv 2 - Antrenarea și evaluarea modelelor de Machine Learning
Set de date: clean_predictive_maintenance.csv (preprocesat în Obiectivul 1)
Strategie de evaluare: 10-Fold Stratified Cross-Validation
Algoritmi: k-Nearest Neighbors (k-NN) și Random Forest (cu variații de hiperparametri)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

# ==============================================================================
# 1. ÎNCĂRCAREA SETULUI DE DATE PREPROCESAT
# ==============================================================================
# Citim fișierul curățat și normalizat generat în etapa anterioară
df = pd.read_csv('clean_predictive_maintenance.csv')

# Ne asigurăm că eticheta țintă (Target) este în format numeric binar (0 și 1),
# indiferent dacă a fost exportată ca boolean (True/False) sau text ('true'/'false')
if df['Target'].dtype == bool:
    df['Target'] = df['Target'].astype(int)
elif df['Target'].dtype == object:
    df['Target'] = df['Target'].astype(str).str.lower().map({'true': 1, 'false': 0, '1': 1, '0': 0})

# Verificăm preventiv să nu fi rămas coloane nepredictive sau care produc data leakage
coloane_excluse = [col for col in ['UDI', 'Product ID', 'Failure Type'] if col in df.columns]
if coloane_excluse:
    df = df.drop(columns=coloane_excluse)

# Separăm variabilele de intrare (X) de variabila țintă (y)
X = df.drop(columns=['Target']).astype(float)
y = df['Target'].astype(int)

print(f"Set de date încărcat: {X.shape[0]} înregistrări, {X.shape[1]} caracteristici.")
print(f"Distribuția claselor -> Fără defect (0): {(y == 0).sum()} | Defect (1): {(y == 1).sum()}\n")

# ==============================================================================
# 2. CONFIGURAREA VALIDĂRII (10-FOLD CROSS-VALIDATION) ȘI A METRICILOR
# ==============================================================================
# StratifiedKFold împarte datele în 10 fold-uri păstrând proporția exactă a clasei minoritare (defecte),
# echivalentul opțiunii 'sampling type = automatic' din RapidMiner.
cv_strategy = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Definim 4 metrici relevante pentru un set de date dezechilibrat:
# - accuracy: procentul total de predicții corecte
# - precision: proporția alarmelor reale din totalul defecțiunilor prezise
# - recall: proporția defecțiunilor reale detectate de model (critic în mentenanță)
# - roc_auc: capacitatea globală a modelului de a separa cele două clase
scoring_metrics = {
    'Accuracy': 'accuracy',
    'Precision': 'precision',
    'Recall': 'recall',
    'AUC': 'roc_auc'
}

# ==============================================================================
# 3. DEFINIREA MODELELOR ȘI A VARIAȚIILOR DE HIPERPARAMETRI
# ==============================================================================
models = {
    # Model 1: k-NN (algoritm bazat pe distanțe, valorifică normalizarea Z-score)
    # Configurația 1 (Default): 5 vecini, vot egal (uniform)
    'k-NN (Default: k=5, uniform)': KNeighborsClassifier(
        n_neighbors=5,
        weights='uniform',
        metric='euclidean'
    ),
    # Configurația 2 (Modificată): 15 vecini, vot ponderat invers proporțional cu distanța
    # Efect așteptat: netezește frontiera de decizie și reduce influența zgomotului
    'k-NN (Modificat: k=15, distance)': KNeighborsClassifier(
        n_neighbors=15,
        weights='distance',
        metric='euclidean'
    ),

    # Model 2: Random Forest (ansamblu de arbori de decizie)
    # Configurația 1 (Default): 100 de arbori, adâncime maximă 10, criteriul entropy (gain_ratio)
    'RF (Default: 100 trees, depth=10)': RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        criterion='entropy',
        random_state=42,
        n_jobs=-1
    ),
    # Configurația 2 (Modificată): 200 de arbori, adâncime maximă 20, criteriul gini
    # Efect așteptat: arborii mai adânci surprind interacțiuni complexe între cuplu, turație și uzură,
    # crescând scorurile Recall și Precision pentru defecțiunile rare
    'RF (Modificat: 200 trees, depth=20, gini)': RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        criterion='gini',
        random_state=42,
        n_jobs=-1
    )
}

# ==============================================================================
# 4. ANTRENAREA ȘI EVALUAREA PRIN 10-FOLD CROSS-VALIDATION
# ==============================================================================
rezultate = []

for nume_model, model in models.items():
    print(f"Se evaluează: {nume_model}...")
    scoruri = cross_validate(model, X, y, cv=cv_strategy, scoring=scoring_metrics)
    
    rezultate.append({
        'Model': nume_model,
        'Accuracy': scoruri['test_Accuracy'].mean(),
        'Precision': scoruri['test_Precision'].mean(),
        'Recall': scoruri['test_Recall'].mean(),
        'AUC': scoruri['test_AUC'].mean()
    })

df_rezultate = pd.DataFrame(rezultate)

print("\n=== REZULTATE FINALE (10-FOLD CROSS-VALIDATION) ===")
print(df_rezultate.to_string(index=False, float_format=lambda val: f"{val:.4f}"))

# Salvăm tabelul de rezultate în format CSV pentru documentație
df_rezultate.to_csv('rezultate_modele.csv', index=False)

# ==============================================================================
# 5. VIZUALIZAREA COMPARATIVĂ A PERFORMANȚELOR (MATPLOTLIB)
# ==============================================================================
ax = df_rezultate.set_index('Model').plot(
    kind='bar',
    figsize=(11, 6),
    ylim=(0.4, 1.05),
    colormap='viridis',
    edgecolor='black',
    width=0.75
)

plt.title('Comparația performanței modelelor (10-Fold Stratified Cross-Validation)', fontsize=13, pad=12)
plt.ylabel('Scor mediu', fontsize=11)
plt.xlabel('')
plt.xticks(rotation=15, ha='right', fontsize=10)
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.legend(title='Metrici', loc='lower right', frameon=True)

# Adăugăm valorile numerice deasupra fiecărei bare pentru claritate
for container in ax.containers:
    ax.bar_label(container, fmt='%.3f', fontsize=8, padding=3, rotation=90)

plt.tight_layout()
plt.savefig('comparatie_modele.png', dpi=300)
plt.show()