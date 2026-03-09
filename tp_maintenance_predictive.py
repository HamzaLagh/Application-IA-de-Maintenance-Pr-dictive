import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, ConfusionMatrixDisplay)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import mean_absolute_error, r2_score

np.random.seed(42)


# ===========================================================
# 1. GENERATION DU DATASET AI4I 2020
# ===========================================================

n = 10000

uid = np.arange(1, n + 1)
product_type = np.random.choice(['L', 'M', 'H'], size=n, p=[0.6, 0.3, 0.1])
product_id = [f"{t}{i+1:05d}" for i, t in enumerate(product_type)]

air_temp = np.cumsum(np.random.randn(n) * 0.1)
air_temp = (air_temp - air_temp.mean()) / air_temp.std() * 2 + 300

process_temp = np.cumsum(np.random.randn(n) * 0.1)
process_temp = (process_temp - process_temp.mean()) / process_temp.std() * 1 + air_temp + 10

rot_speed = np.random.normal(1500, 150, n).clip(1000, 2500).astype(int)
torque = np.random.normal(40, 10, n).clip(0)

wear_map = {'L': 2, 'M': 3, 'H': 5}
tool_wear = np.array([wear_map[t] for t in product_type]) * np.random.randint(1, 50, n)
tool_wear = tool_wear.clip(0, 250).astype(int)

TWF = ((tool_wear >= 200) & (tool_wear <= 240)).astype(int)
HDF = ((process_temp - air_temp < 8.6) & (rot_speed < 1380)).astype(int)
power = torque * (rot_speed * 2 * np.pi / 60)
PWF = ((power < 3500) | (power > 9000)).astype(int)
osf_threshold = np.where(product_type == 'L', 11000, np.where(product_type == 'M', 12000, 13000))
OSF = ((tool_wear * torque) > osf_threshold).astype(int)
RNF = (np.random.rand(n) < 0.001).astype(int)
machine_failure = ((TWF + HDF + PWF + OSF + RNF) > 0).astype(int)

df = pd.DataFrame({
    'UDI': uid,
    'Product ID': product_id,
    'Type': product_type,
    'Air temperature [K]': air_temp.round(1),
    'Process temperature [K]': process_temp.round(1),
    'Rotational speed [rpm]': rot_speed,
    'Torque [Nm]': torque.round(1),
    'Tool wear [min]': tool_wear,
    'Machine failure': machine_failure,
    'TWF': TWF, 'HDF': HDF, 'PWF': PWF, 'OSF': OSF, 'RNF': RNF
})

print("=" * 60)
print("APERCU DU DATASET")
print("=" * 60)
print(df.head(10).to_string())
print(f"\nDimensions : {df.shape}")


# ===========================================================
# 2. ANALYSE EXPLORATOIRE
# ===========================================================

print("\n" + "=" * 60)
print("STATISTIQUES DESCRIPTIVES")
print("=" * 60)
print(df.describe().round(2).to_string())

print("\nValeurs manquantes :", df.isnull().sum().sum())

vc = df['Machine failure'].value_counts()
print(f"\nTaux de defaillance global : {vc[1]/len(df)*100:.2f}%")

print("\nRepartition par type produit :")
print(df.groupby('Type')['Machine failure'].agg(['count', 'sum', 'mean']).round(3).to_string())

print("\nModes de defaillance :")
for col in ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']:
    print(f"  {col}: {df[col].sum()} cas ({df[col].mean()*100:.2f}%)")


# ===========================================================
# 3. VISUALISATIONS EDA
# ===========================================================

num_cols = ['Air temperature [K]', 'Process temperature [K]',
            'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Analyse exploratoire — Donnees de maintenance", fontsize=14, fontweight='bold')

for i, col in enumerate(num_cols):
    ax = axes[i // 3][i % 3]
    ax.hist(df[col], bins=40, color='steelblue', edgecolor='white', alpha=0.85)
    ax.set_title(col, fontsize=10)
    ax.set_ylabel("Frequence")
    ax.grid(True, alpha=0.3)

ax = axes[1][2]
failure_by_type = df.groupby('Type')['Machine failure'].mean() * 100
bars = ax.bar(failure_by_type.index, failure_by_type.values, color=['#e74c3c', '#3498db', '#2ecc71'])
ax.set_title("Taux de defaillance par type de produit", fontsize=10)
ax.set_ylabel("Taux (%)")
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, failure_by_type.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, f'{val:.1f}%', ha='center', fontsize=9)

plt.tight_layout()
plt.savefig('./fig1_eda_distributions.png', dpi=150, bbox_inches='tight')
plt.close()


fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Relation variables — defaillance machine", fontsize=13, fontweight='bold')

ax = axes[0]
for label, color in [(0, '#3498db'), (1, '#e74c3c')]:
    mask = df['Machine failure'] == label
    ax.scatter(df.loc[mask, 'Rotational speed [rpm]'], df.loc[mask, 'Torque [Nm]'],
               c=color, alpha=0.3, s=8, label='Defaillance' if label == 1 else 'Normal')
ax.set_xlabel("Vitesse de rotation (tr/min)")
ax.set_ylabel("Couple (Nm)")
ax.set_title("Vitesse vs Couple")
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[1]
modes = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
counts = [df[m].sum() for m in modes]
bars = ax.bar(modes, counts, color=['#e74c3c', '#e67e22', '#f39c12', '#9b59b6', '#1abc9c'])
ax.set_title("Nombre de cas par mode de defaillance")
ax.set_ylabel("Occurrences")
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, str(val), ha='center', fontsize=9)

plt.tight_layout()
plt.savefig('./fig2_failure_analysis.png', dpi=150, bbox_inches='tight')
plt.close()


# ===========================================================
# 4. PREPARATION DES DONNEES
# ===========================================================

le = LabelEncoder()
df['Type_encoded'] = le.fit_transform(df['Type'])

features = ['Type_encoded', 'Air temperature [K]', 'Process temperature [K]',
            'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']

df['temp_diff']  = df['Process temperature [K]'] - df['Air temperature [K]']
df['power']      = df['Torque [Nm]'] * (df['Rotational speed [rpm]'] * 2 * np.pi / 60)
df['wear_torque']= df['Tool wear [min]'] * df['Torque [Nm]']

features_enriched = features + ['temp_diff', 'power', 'wear_torque']

X = df[features_enriched]
y = df['Machine failure']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain : {X_train.shape[0]} | Test : {X_test.shape[0]}")
print(f"Defaillances train : {y_train.sum()} ({y_train.mean()*100:.1f}%)")
print(f"Defaillances test  : {y_test.sum()}  ({y_test.mean()*100:.1f}%)")


# ===========================================================
# 5. COMPARAISON DE MODELES
# ===========================================================

models = {
    'Regression Logistique': LogisticRegression(max_iter=1000, random_state=42),
    'Arbre de Decision':     DecisionTreeClassifier(max_depth=8, random_state=42),
    'Random Forest':         RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting':     GradientBoostingClassifier(n_estimators=100, random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

print("\n" + "=" * 60)
print("COMPARAISON DES MODELES (Cross-validation 5-fold)")
print("=" * 60)

for name, model in models.items():
    scores = cross_val_score(model, X_scaled, y, cv=cv, scoring='roc_auc')
    results[name] = scores
    print(f"{name:<30} AUC = {scores.mean():.4f} +/- {scores.std():.4f}")

fig, ax = plt.subplots(figsize=(10, 5))
names = list(results.keys())
means = [r.mean() for r in results.values()]
stds  = [r.std()  for r in results.values()]

bars = ax.barh(names, means, xerr=stds, color='steelblue', alpha=0.8, capsize=5)
ax.set_xlabel("AUC (ROC)")
ax.set_title("Comparaison des modeles — AUC en cross-validation")
ax.set_xlim(0.5, 1.0)
ax.grid(True, alpha=0.3, axis='x')
for bar, val in zip(bars, means):
    ax.text(val + 0.002, bar.get_y() + bar.get_height()/2, f'{val:.4f}', va='center', fontsize=9)

plt.tight_layout()
plt.savefig('./fig3_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()


# ===========================================================
# 6. MODELE FINAL — RANDOM FOREST
# ===========================================================

rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

y_pred      = rf.predict(X_test)
y_pred_prob = rf.predict_proba(X_test)[:, 1]

print("\n" + "=" * 60)
print("RANDOM FOREST — RESULTATS SUR LE JEU DE TEST")
print("=" * 60)
print(classification_report(y_test, y_pred, target_names=['Normal', 'Defaillance']))
print(f"AUC-ROC : {roc_auc_score(y_test, y_pred_prob):.4f}")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Random Forest — Evaluation du modele", fontsize=13, fontweight='bold')

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Normal', 'Defaillance'])
disp.plot(ax=axes[0], colorbar=False, cmap='Blues')
axes[0].set_title("Matrice de confusion")

fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
auc = roc_auc_score(y_test, y_pred_prob)
axes[1].plot(fpr, tpr, color='steelblue', lw=2, label=f'AUC = {auc:.4f}')
axes[1].plot([0, 1], [0, 1], 'k--', lw=1)
axes[1].set_xlabel("Taux faux positifs")
axes[1].set_ylabel("Taux vrais positifs")
axes[1].set_title("Courbe ROC")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

importances = rf.feature_importances_
idx = np.argsort(importances)
axes[2].barh([features_enriched[i] for i in idx], importances[idx], color='steelblue', alpha=0.8)
axes[2].set_title("Importance des variables")
axes[2].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('./fig4_rf_evaluation.png', dpi=150, bbox_inches='tight')
plt.close()


# ===========================================================
# 7. MODELES PAR MODE DE DEFAILLANCE
# ===========================================================

print("\n" + "=" * 60)
print("MODELES PAR MODE DE DEFAILLANCE")
print("=" * 60)

for mode in ['TWF', 'HDF', 'PWF', 'OSF']:
    y_mode = df[mode]
    if y_mode.sum() < 10:
        print(f"  {mode}: pas assez de cas ({y_mode.sum()}), ignore.")
        continue
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_scaled, y_mode, test_size=0.2, random_state=42, stratify=y_mode)
    m = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    m.fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, m.predict_proba(X_te)[:, 1])
    print(f"  {mode}: AUC = {auc:.4f} | Cas = {y_mode.sum()}")


# ===========================================================
# 8. SYSTEME D'ALERTE
# ===========================================================

threshold_alert  = 0.3
threshold_critic = 0.6

df_test = pd.DataFrame(X_test, columns=features_enriched)
df_test['prob_failure'] = y_pred_prob
df_test['real_failure'] = y_test.values

def classify_alert(p):
    if p >= threshold_critic:
        return 'CRITIQUE'
    elif p >= threshold_alert:
        return 'ALERTE'
    return 'NORMAL'

df_test['alert'] = df_test['prob_failure'].apply(classify_alert)

print("\n" + "=" * 60)
print("SYSTEME D'ALERTE — SIMULATION")
print("=" * 60)
print(df_test['alert'].value_counts().to_string())
print(f"\nPrecision alerte CRITIQUE : {(df_test[df_test['alert']=='CRITIQUE']['real_failure']==1).mean():.2%}")
print(f"Precision alerte ALERTE   : {(df_test[df_test['alert']=='ALERTE']['real_failure']==1).mean():.2%}")
print(f"Defaillances non detectees (NORMAL) : {(df_test[df_test['alert']=='NORMAL']['real_failure']==1).sum()}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Systeme d'alerte predictive", fontsize=13, fontweight='bold')

colors_map = {'NORMAL': '#2ecc71', 'ALERTE': '#f39c12', 'CRITIQUE': '#e74c3c'}
alert_counts = df_test['alert'].value_counts()
axes[0].pie(alert_counts.values,
            labels=alert_counts.index,
            colors=[colors_map[k] for k in alert_counts.index],
            autopct='%1.1f%%', startangle=90)
axes[0].set_title("Repartition des alertes")

for alert, color in colors_map.items():
    subset = df_test[df_test['alert'] == alert]['prob_failure']
    axes[1].hist(subset, bins=30, alpha=0.6, label=alert, color=color)
axes[1].axvline(threshold_alert,  color='orange', linestyle='--', label=f'Seuil alerte ({threshold_alert})')
axes[1].axvline(threshold_critic, color='red',    linestyle='--', label=f'Seuil critique ({threshold_critic})')
axes[1].set_xlabel("Probabilite de defaillance")
axes[1].set_ylabel("Frequence")
axes[1].set_title("Distribution des probabilites par niveau d'alerte")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('./fig5_alert_system.png', dpi=150, bbox_inches='tight')
plt.close()


# ===========================================================
# 9. REGRESSION — PREVISION DE L'USURE OUTIL
# ===========================================================

X_reg = df[features_enriched]
y_reg = df['Tool wear [min]']

X_tr, X_te, y_tr, y_te = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
scaler_r = StandardScaler()
X_tr_s   = scaler_r.fit_transform(X_tr)
X_te_s   = scaler_r.transform(X_te)

gbr = GradientBoostingRegressor(n_estimators=100, random_state=42)
gbr.fit(X_tr_s, y_tr)
y_pred_reg = gbr.predict(X_te_s)

mae = mean_absolute_error(y_te, y_pred_reg)
r2  = r2_score(y_te, y_pred_reg)

print("\n" + "=" * 60)
print("REGRESSION — PREVISION DE L'USURE DE L'OUTIL")
print("=" * 60)
print(f"MAE : {mae:.2f} min  |  R2 : {r2:.4f}")

fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(y_te, y_pred_reg, alpha=0.3, s=10, color='steelblue')
ax.plot([y_te.min(), y_te.max()], [y_te.min(), y_te.max()], 'r--', lw=1.5)
ax.set_xlabel("Usure reelle (min)")
ax.set_ylabel("Usure predite (min)")
ax.set_title(f"Prevision de l'usure outil — R2 = {r2:.4f}")
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('./fig6_wear_regression.png', dpi=150, bbox_inches='tight')
plt.close()


# ===========================================================
# 10. SYNTHESE
# ===========================================================

print("\n" + "=" * 60)
print("SYNTHESE — PROPOSITION A LA DIRECTION")
print("=" * 60)

print(f"""
Dataset     : {len(df)} observations | {len(features_enriched)} features | 0 valeur manquante
Defaillances: {df['Machine failure'].sum()} cas ({df['Machine failure'].mean()*100:.2f}%)

PERFORMANCE — Random Forest
  AUC-ROC  : {roc_auc_score(y_test, y_pred_prob):.4f}

MODES DE DEFAILLANCE
  TWF (usure outil)        : {df['TWF'].sum()} cas
  HDF (dissipation therm.) : {df['HDF'].sum()} cas
  PWF (panne de courant)   : {df['PWF'].sum()} cas
  OSF (surdeformation)     : {df['OSF'].sum()} cas
  RNF (aleatoire)          : {df['RNF'].sum()} cas

RECOMMANDATIONS
  1. Deployer le modele Random Forest en production
  2. Surveiller en priorite : usure outil, couple, vitesse de rotation
  3. Declencher une maintenance preventive si probabilite > 30%
  4. Remplacer l'outil avant 200 min d'usure
  5. Integrer un tableau de bord temps reel avec niveaux d'alerte

Figures generees : fig1 a fig6 dans ./
""")
