# MM-CTR Challenge : Task 1 & 2, optimisation en cascade

Projet réalisé pour le challenge **Multimodal CTR Prediction** de l'atelier
**EReL@MIR (WWW 2025)**, sous-tâche « Task 1 & 2 : Cascaded Optimization of Both Tasks ».

- Page du challenge : https://erel-mir.github.io/challenge/mmctr-track2/
- Compétition Codabench : https://www.codabench.org/competitions/5372/
- Code de base : https://github.com/reczoo/WWW2025_MMCTR_Challenge (baseline DIN avec FuxiCTR)

**Auteur :** LAMRINI Houda
**Username Codabench :** houdalamrini

![Résumé graphique](results/graphical_abstract.png)

---

## 1. Objectif

Prédire la probabilité qu'un utilisateur clique sur une vidéo (CTR). Le challenge impose une
approche **en cascade** : deux modèles distincts, entraînés séparément.

| Étape | Rôle | Sortie |
|---|---|---|
| **Task 1** | Construire des embeddings multimodaux de 128 dimensions pour chaque vidéo | `item_emb_d128` dans `item_info.parquet` |
| **Task 2** | Entraîner un modèle CTR qui utilise ces embeddings (figés) | Probabilité de clic (pCTR) |

Une fois la Task 1 terminée, les embeddings ne sont plus modifiés pendant l'entraînement du
modèle CTR.

## 2. Données

Dataset **MicroLens_1M_x2** (version corrigée, sans fuite de labels), issu de MicroLens-1M :
environ 1 million d'utilisateurs et 90 000 vidéos.

| Fichier | Contenu |
|---|---|
| `train.parquet` | Interactions d'entraînement |
| `valid.parquet` | Interactions de validation |
| `test_unlabeled.parquet` | Test sans labels (343 025 lignes) |
| `item_info.parquet` | `item_id`, `item_tags`, embedding 128D |
| `item_raw_feature.parquet` | Titre, tags, likes, vues, embeddings BERT (768D) et CLIP-RN50 (1024D) |

Les données ne sont **pas** incluses dans ce dépôt (taille). Elles se téléchargent depuis la
page Codabench de la compétition.

**Échantillon utilisé pour la version finale (essai C) :** **100 % du train** (6 155 540 lignes) et
environ **un tiers de la validation** (114 000 lignes). Les blocs de 2 000 lignes sont pris
régulièrement sur **tout le fichier**. Le test reste **complet** (343 025 lignes). Les essais
intermédiaires A et B ont utilisé 50 % du train (3 078 000 lignes) avec la même validation.

## 3. Méthode

### Task 1 : embeddings multimodaux

1. **PCA sur le texte** : embeddings BERT (768D) réduits à 64 dimensions.
2. **PCA sur l'image** : embeddings CLIP-RN50 (1024D) réduits à 64 dimensions.
3. **Mise à l'échelle** de chaque bloc (écart-type global ramené à 1), puis **concaténation** :
   64 + 64 = **128 dimensions**.
4. **Écriture** dans la colonne `item_emb_d128` de `item_info.parquet`. La première ligne
   (padding) reste à zéro, comme l'exige le baseline.

Les PCA sont incrémentales (`IncrementalPCA`, lots de 4 000 vidéos) pour limiter la mémoire.
Seule la colonne `item_emb_d128` est modifiée.

### Task 2 : modèle CTR (DIN, FuxiCTR 2.3.10)

Modèle **DIN** (Deep Interest Network) du baseline : attention de la vidéo cible sur
l'historique de l'utilisateur, puis perceptron multicouche.

| Paramètre | Valeur |
|---|---|
| `embedding_dim` | 32 |
| `dnn_hidden_units` | [1024, 512, 256] |
| `net_dropout` | **0.3** (baseline : 0.1) |
| `embedding_regularizer` | **1e-5** (baseline : 1e-6) |
| `learning_rate` | 1e-3 |
| `batch_size` | 8192 |
| Époques | maximum 10, arrêt anticipé (patience de 3) sur l'AUC de validation |
| Matériel | GPU Tesla T4 (Google Colab pour A et B, Kaggle pour C) |

Dropout et régularisation ont été augmentés pour limiter le surapprentissage. L'arrêt anticipé
s'est déclenché à l'époque 8 pour l'essai A et à l'époque 10 pour l'essai C ; le meilleur modèle est rechargé pour l'évaluation.

## 4. Résultats

### AUC de validation (même validation de 114 000 lignes pour les trois essais)

| Essai | Part du train | Embeddings | Plateforme | AUC validation | logloss |
|---|---|---|---|---|---|
| A | 50 % | PCA (Task 1) | Colab (T4) | 0.737070 | 0.439714 |
| B | 50 % | d'origine | Colab (T4) | 0.735762 | 0.442191 |
| **C (final)** | **100 %** | **PCA (Task 1)** | **Kaggle (T4)** | **0.767062** | **0.421987** |

### Score officiel Codabench

| Dernier score officiel | AUC_Task1&2 |
|---|---|
| `prediction.zip` (DIN + embeddings PCA, 80 000 lignes d'entraînement, test complet de 343 025 lignes) | **0.6124** |

Ce score est cohérent avec l'AUC de validation de cette version (0.619).

### Évolution avec la quantité de données (embeddings PCA)

| Lignes d'entraînement | AUC validation |
|---|---|
| 80 000 (premières versions, CPU) | 0.619038 |
| 3 078 000 (50 %, GPU) | 0.737070 |
| 6 155 540 (100 %, GPU) | 0.767062 |

Les premières versions utilisaient une validation plus petite : la comparaison avec elles n'est qu'indicative.

### Historique complet des essais

| Étape | Données et matériel | Embeddings / modèle | Résultat (AUC validation) |
|---|---|---|---|
| 1. Premières versions (PC, sans GPU) | 80 000 lignes de train, début du fichier | DIN, embeddings d'origine | 0.611820 |
| | idem | DIN, embeddings PCA (Task 1) | 0.619038 (score Codabench de cette version : 0.6124) |
| | idem | DIN + couche Transformer (non retenue) | 0.523257 |
| 2. Colab sans GPU | ≈ 300 000 lignes (5 % du train) | DIN, embeddings PCA | 0.662024 |
| | 20 % du train | DIN, embeddings PCA | entraînement interrompu (session Colab perdue après plusieurs heures) |
| 3. Colab avec GPU T4 (essais A et B) | 50 % du train (3 078 000 lignes) | A : PCA ; B : d'origine | A : 0.737070 ; B : 0.735762 |
| 4. Kaggle avec GPU T4 (essai C, final) | 100 % du train (6 155 540 lignes) | PCA | **0.767062** |

Les premières versions utilisaient une validation plus petite : leur comparaison avec A, B et C n'est qu'indicative.

### Fichier de prédiction de l'essai C

Le fichier de prédiction de l'essai C est `prediction.zip` : il contient `prediction.csv` avec l'en-tête `ID,Task1&2` et 343 025 lignes de données (test complet).

## 5. Analyse et limites

- **Effet de la quantité de données.** C'est le facteur le plus net : l'AUC de validation passe
  de 0.62 (80 000 lignes) à 0.737 (50 % du train) puis 0.767 (100 % du train). Entre ces
  versions, le matériel (GPU) et les réglages (dropout, régularisation) ont aussi changé : la
  quantité de données n'est donc pas la seule cause.
- **Effet de la Task 1.** À 50 % du train, les embeddings PCA donnent 0.7371 contre 0.7358 pour
  les embeddings d'origine (+0.0013). Chaque essai n'a été exécuté **qu'une fois** : cet écart
  est trop petit pour conclure. L'essai B n'a pas été refait à 100 %.
- **Validation.** Seul un tiers de la validation a été utilisé.
- **Test complet.** La prédiction finale couvre l'intégralité du test (343 025 lignes).
- **Respect des règles du challenge.** Aucune donnée externe, un seul réseau de neurones, pas
  d'ensemble de modèles, pas d'augmentation de données, et aucune feature ajoutée : seul
  `item_emb_d128` a été modifié côté données.

## 6. Reproduction

Deux notebooks contiennent le pipeline complet, avec leurs sorties :

- **`mmctr_kaggle_100pct.ipynb`** : essai C (final), 100 % du train, Kaggle avec GPU.
- **`mmctr_colab.ipynb`** : essais A et B, 50 % du train, Google Colab avec GPU T4.

Étapes (identiques dans les deux) :

1. Mettre les 5 fichiers `.parquet` du challenge sur Drive (Colab : `mmctr_data/`) ou dans un Dataset Kaggle.
2. Activer le GPU, puis exécuter les cellules dans l'ordre : GPU et part des données, code du
   challenge, échantillon, réglages, **Task 1** (embeddings PCA), **Task 2** (entraînement du DIN),
   prédiction sur le test complet, création de `prediction.zip` (en-tête `ID,Task1&2`).
3. Envoyer `prediction.zip` sur Codabench (*My Submissions*, phase *Never-End Research Phase #2*).

## 7. Contenu du dépôt

| Élément | Rôle |
|---|---|
| `README.md` | Description du projet, méthode, résultats |
| `mmctr_kaggle_100pct.ipynb` | Essai C (final) : 100 % du train, résultats affichés |
| `mmctr_colab.ipynb` | Essais A et B : 50 % du train, résultats affichés |
| `results/` | Résumé graphique (`graphical_abstract.png`) et résultats chiffrés (`resultats.md`, `resultats.csv`) |

Le code du challenge (FuxiCTR, modèle DIN, scripts d'entraînement et de prédiction) n'est pas copié dans ce dépôt : les notebooks le récupèrent automatiquement avec `git clone` depuis le dépôt officiel https://github.com/reczoo/WWW2025_MMCTR_Challenge. La Task 1 (embeddings PCA) et la création de l'échantillon sont écrites directement dans les notebooks.

## 8. Pistes d'amélioration

- Répéter chaque essai avec plusieurs graines pour mesurer la variabilité de l'AUC.
- Refaire la comparaison embeddings PCA / d'origine à 100 % du train et sur toute la validation.
- Comparer d'autres méthodes de réduction ou de fusion que la PCA (autoencodeur, projection apprise).
- Régler un hyperparamètre à la fois (dropout, taux d'apprentissage, taille du MLP).

## Références

- Challenge EReL@MIR 2025, MMCTR : https://erel-mir.github.io/challenge/mmctr-track2/
- Baseline reczoo : https://github.com/reczoo/WWW2025_MMCTR_Challenge
- FuxiCTR : https://github.com/reczoo/FuxiCTR
- Ni et al., *A Content-Driven Micro-Video Recommendation Dataset at Scale*, arXiv 2023 (MicroLens).
