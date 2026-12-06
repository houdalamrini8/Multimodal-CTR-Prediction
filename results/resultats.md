# Résultats : MM-CTR Task 1 & 2 (version finale)

Entraînement sur GPU Tesla T4. Même validation (114 000 lignes, un tiers) pour les trois essais.
Une seule exécution par essai.

| Essai | Part du train | Embeddings | Plateforme | AUC validation | logloss |
|---|---|---|---|---|---|
| A | 50 % (3 078 000 lignes) | PCA (Task 1) | Colab | 0.737070 | 0.439714 |
| B | 50 % (3 078 000 lignes) | d'origine | Colab | 0.735762 | 0.442191 |
| **C (final)** | **100 % (6 155 540 lignes)** | **PCA (Task 1)** | **Kaggle** | **0.767062** | **0.421987** |

Arrêt anticipé : époque 8 (essai A), époque 10 (essai C), meilleur modèle rechargé.
L'écart A − B (+0.0013) est trop faible pour conclure (une seule exécution par essai).

# Résultat final : AUC de validation = 0.767062

*Essai C : DIN + embeddings PCA, 100 % du train (6 155 540 lignes), logloss 0.421987.*

## Évolution avec la quantité de données (embeddings PCA)

| Lignes d'entraînement | AUC validation |
|---|---|
| 80 000 (première version, CPU) | 0.619038 |
| 3 078 000 (50 %) | 0.737070 |
| 6 155 540 (100 %) | 0.767062 |
