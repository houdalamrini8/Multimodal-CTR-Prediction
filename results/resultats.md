# Résultats : MM-CTR Task 1 & 2 (version finale)

Entraînement sur GPU (Google Colab), ≈ 50 % du train (≈ 3,1 M lignes), ≈ 114 000 lignes de validation.
Même échantillon et même validation pour A et B. Une seule exécution par essai.

| Essai | Embeddings | AUC validation | logloss |
|---|---|---|---|
| A | PCA (Task 1) | 0.737070 | 0.439714 |
| B | d'origine | 0.735762 | 0.442191 |

Écart A − B : +0.0013 (trop faible pour conclure).

Arrêt anticipé de l'essai A à l'époque 8.

**Score Codabench (AUC_Task1&2), essai A, test complet de 343 025 lignes : [À COMPLÉTER]**

## Premières versions (CPU, moins de données)

| Lignes d'entraînement | Embeddings | AUC validation |
|---|---|---|
| 80 000 | PCA | 0.619038 |
| ≈ 300 000 (5 %) | PCA | 0.662024 |
