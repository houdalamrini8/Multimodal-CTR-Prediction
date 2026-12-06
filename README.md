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

**Échantillon utilisé pour cette version :** environ **50 % du train** (≈ 3,1 millions de lignes)
et environ **un tiers de la validation** (≈ 114 000 lignes). Les blocs de 2 000 lignes sont pris
régulièrement sur **tout le fichier** (et non seulement au début). Le test reste **complet**
(343 025 lignes).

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
| Matériel | GPU (Google Colab) |

Dropout et régularisation ont été augmentés pour limiter le surapprentissage. L'arrêt anticipé
s'est déclenché à l'époque 8 pour l'essai A ; le meilleur modèle est rechargé pour l'évaluation.

## 4. Résultats

### AUC de validation (même échantillon, même validation pour les deux essais)

| Essai | Embeddings | AUC validation | logloss |
|---|---|---|---|
| **A** | **PCA (Task 1)** | **0.737070** | 0.439714 |
| B | d'origine | 0.735762 | 0.442191 |

### Score officiel Codabench

| Soumission | AUC_Task1&2 |
|---|---|
| `prediction.zip` (essai A : DIN + embeddings PCA, test complet de 343 025 lignes) | **[À COMPLÉTER]** |

### Évolution avec la quantité de données (premières versions, CPU)

| Lignes d'entraînement | Embeddings | AUC validation |
|---|---|---|
| 80 000 | PCA | 0.619038 |
| ≈ 300 000 (5 %) | PCA | 0.662024 |
| ≈ 3,1 M (≈ 50 %, GPU) | PCA | 0.737070 |

Ces valeurs ne sont pas strictement comparables : la taille de la validation change d'un essai à l'autre.

## 5. Analyse et limites

- **Effet de la quantité de données.** C'est le facteur le plus net : l'AUC de validation passe
  de 0.62 à 0.74 quand l'entraînement passe de 80 000 lignes à environ 3,1 millions.
- **Effet de la Task 1.** Les embeddings PCA donnent 0.7371 contre 0.7358 pour les embeddings
  d'origine (+0.0013, logloss un peu meilleur). Chaque essai n'a été exécuté **qu'une fois** :
  cet écart est trop petit pour conclure à une supériorité. On peut seulement dire que la PCA
  fait au moins aussi bien.
- **Données.** Environ la moitié du train seulement a été utilisée (limite de mémoire de Colab) ;
  utiliser tout le train pourrait améliorer le score, sans garantie.
- **Validation.** Seul un tiers de la validation a été utilisé.
- **Test complet.** La prédiction finale couvre l'intégralité du test (343 025 lignes).
- **Respect des règles du challenge.** Aucune donnée externe, un seul réseau de neurones, pas
  d'ensemble de modèles, pas d'augmentation de données, et aucune feature ajoutée : seul
  `item_emb_d128` a été modifié côté données.

## 6. Reproduction

Tout le pipeline est dans le notebook **`mmctr_colab.ipynb`** (Google Colab, GPU T4 recommandé).

1. Placer les 5 fichiers `.parquet` du challenge dans `Mon Drive/mmctr_data/`.
2. Activer le GPU : *Exécution* → *Modifier le type d'exécution* → T4.
3. Exécuter les cellules dans l'ordre :
   - 1 à 4 : Drive, GPU et choix de la part des données (`PART_TRAIN`), code du challenge, copie des données ;
   - 5 : création de l'échantillon ;
   - 6 : réglages du modèle ;
   - 7 : **Task 1** (embeddings PCA) ;
   - 8 : **Task 2** (entraînement du DIN) ;
   - 9 : sauvegarde sur Drive ;
   - 10 et 11 : prédiction sur le test complet et création de `prediction.zip` (en-tête `ID,Task1&2`) ;
   - 12 (facultatif) : essai B avec les embeddings d'origine.
4. Envoyer `prediction.zip` sur Codabench (*My Submissions*, phase *Never-End Research Phase #2*).

## 7. Contenu du dépôt

| Élément | Rôle |
|---|---|
| `mmctr_colab.ipynb` | Pipeline complet de cette version (échantillon, Task 1, Task 2, prédiction) |
| `config/` | Configuration du modèle et des données |
| `src/` | Code du modèle DIN et du chargement des données (baseline) |
| `run_param_tuner.py`, `run_expid.py`, `prediction.py` | Entraînement et prédiction (baseline) |
| `make_small.py`, `make_embeddings.py` | Scripts locaux des premières versions (CPU), équivalents aux cellules 5 et 7 du notebook |
| `results/` | Résumé graphique (`graphical_abstract.png`) et résultats chiffrés (`resultats.md`, `resultats.csv`) |
| `DIN_microlens_mmctr_tuner_config_01.csv` | Journal des essais A et B (AUC et logloss de validation) |

## 8. Pistes d'amélioration

- Entraîner sur 100 % du train et sur toute la validation.
- Répéter chaque essai avec plusieurs graines pour mesurer la variabilité de l'AUC.
- Comparer d'autres méthodes de réduction ou de fusion que la PCA (autoencodeur, projection apprise).
- Régler un hyperparamètre à la fois (dropout, taux d'apprentissage, taille du MLP).

## Références

- Challenge EReL@MIR 2025, MMCTR : https://erel-mir.github.io/challenge/mmctr-track2/
- Baseline reczoo : https://github.com/reczoo/WWW2025_MMCTR_Challenge
- FuxiCTR : https://github.com/reczoo/FuxiCTR
- Ni et al., *A Content-Driven Micro-Video Recommendation Dataset at Scale*, arXiv 2023 (MicroLens).
