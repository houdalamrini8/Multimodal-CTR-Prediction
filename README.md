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
modèle CTR (le « non-trainable » du schéma du challenge).

## 2. Données

Dataset **MicroLens_1M_x2** (version corrigée du dataset, sans fuite de labels), échantillonné à
partir de MicroLens-1M : environ 1 million d'utilisateurs et 90 000 vidéos.

| Fichier | Contenu |
|---|---|
| `train.parquet` | Interactions d'entraînement |
| `valid.parquet` | Interactions de validation |
| `test_unlabeled.parquet` | Test sans labels (343 025 lignes) |
| `item_info.parquet` | `item_id`, `item_tags`, embedding 128D |
| `item_raw_feature.parquet` | Titre, tags, likes, vues, embeddings BERT (768D) et CLIP-RN50 (1024D) |

Les données ne sont **pas** incluses dans ce dépôt (taille). Elles se téléchargent depuis la
page Codabench de la compétition.

## 3. Méthode

### Task 1 : embeddings multimodaux (`make_embeddings.py`)

1. **PCA sur le texte** : embeddings BERT (768D) réduits à 64 dimensions.
2. **PCA sur l'image** : embeddings CLIP-RN50 (1024D) réduits à 64 dimensions.
3. **Mise à l'échelle** de chaque bloc (écart-type global ramené à 1), puis **concaténation** :
   64 + 64 = **128 dimensions**.
4. **Écriture** dans la colonne `item_emb_d128` de `item_info.parquet`. La première ligne
   (padding) reste à zéro, comme l'exige le baseline.

Les PCA sont calculées de façon incrémentale (`IncrementalPCA`, par lots de 4 000 vidéos) pour
tenir dans la mémoire d'un PC sans GPU. Seule la colonne `item_emb_d128` est modifiée : les
données, les découpages et les autres features restent identiques à ceux du baseline.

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
| Arrêt anticipé | patience de 3 époques sur l'AUC de validation |

Ces deux hyperparamètres (dropout, régularisation) ont été augmentés pour limiter le
surapprentissage observé : la perte d'entraînement baissait alors que l'AUC de validation
stagnait. Le modèle est entraîné séparément des embeddings, avec des embeddings figés.

## 4. Résultats

### AUC de validation, même échantillon (80 000 lignes d'entraînement, 20 000 de validation)

| Essai | AUC validation | logloss |
|---|---|---|
| DIN + embeddings d'origine | 0.611820 | 0.575671 |
| **DIN + embeddings PCA (Task 1)** | **0.619038** | 0.577889 |
| DIN + embeddings PCA + couche Transformer (essai Task 2) | 0.523257 | 0.520465 |

### Évolution avec la quantité de données (embeddings d'origine)

| Lignes d'entraînement | AUC validation |
|---|---|
| 50 000 (baseline, paramètres d'origine) | 0.593994 |
| 150 000 (dropout 0.3, régularisation 1e-5) | 0.641561 |

Ces valeurs ne sont pas comparables entre elles : la validation n'est pas la même à chaque fois
(10 000, 30 000 puis 20 000 lignes).

### Score officiel Codabench

| Soumission | AUC_Task1&2 |
|---|---|
| `prediction.zip` (DIN + embeddings PCA, test complet de 343 025 lignes) | **0.6124** |

Le score Codabench (0.6124) est cohérent avec l'AUC de validation de ce modèle (0.619).

## 5. Analyse et limites

- **Effet de la Task 1.** Les embeddings PCA donnent une AUC de validation un peu plus haute que
  les embeddings d'origine (+0.007). Cet écart est petit et provient d'**une seule exécution** :
  il peut être dû au hasard. On ne peut pas conclure à une supériorité nette. Le logloss est,
  lui, légèrement meilleur avec les embeddings d'origine.
- **Essai Transformer (Task 2).** Une couche Transformer ajoutée avant l'attention du DIN a
  dégradé le score (0.523). Elle n'a pas été retenue. La cause n'a pas été étudiée : un
  entraînement sur peu de données peut l'expliquer, mais ce n'est pas vérifié.
- **Quantité de données.** Faute de GPU et de mémoire suffisante, l'entraînement porte sur
  80 000 lignes seulement, prises au début de `train.parquet` (et non tirées au hasard dans tout
  le fichier). Les scores seraient plus élevés avec davantage de données, comme le montre
  l'essai à 150 000 lignes.
- **Test complet.** Conformément à la consigne, la prédiction finale couvre l'intégralité du
  test (343 025 lignes), quelle que soit la part des données utilisée pour l'entraînement.
- **Respect des règles du challenge.** Aucune donnée externe, un seul réseau de neurones, pas
  d'ensemble de modèles, pas d'augmentation de données, et aucune feature ajoutée : seul
  `item_emb_d128` a été modifié côté données.

## 6. Reproduction

### Environnement

```
python -m venv env
env\Scripts\activate
pip install fuxictr==2.3.10 torch pandas pyarrow numpy scikit-learn tqdm pyyaml h5py
```

Sous Windows, il peut être nécessaire d'ajouter le dossier des bibliothèques du `env` au
`PYTHONPATH` pour que les sous-processus de FuxiCTR trouvent `fuxictr` :

```
set PYTHONPATH=D:\mmctr\env\Lib\site-packages
```

### Étapes

1. Télécharger MicroLens_1M_x2 et placer les 5 fichiers `.parquet` dans
   `data/MicroLens_1M_x2_full/`.
2. Créer l'échantillon de travail : `python make_small.py` (train 80 000, valid 20 000, test
   réduit à 10 000 pour l'entraînement).
3. Sauvegarder les embeddings d'origine : copier `item_info.parquet` vers
   `data/item_info_original.parquet`.
4. **Task 1** : `python make_embeddings.py`
5. **Task 2** :
   ```
   python run_param_tuner.py --config config/DIN_microlens_mmctr_tuner_config_01.yaml --gpu -1
   ```
   (`--gpu 0` si un GPU est disponible.) La configuration utilisée est dans
   `config/DIN_microlens_mmctr_tuner_config_01.yaml`.
6. **Prédiction sur le test complet** :
   ```
   copy /Y data\MicroLens_1M_x2_full\test_unlabeled.parquet data\MicroLens_1M_x2\
   python prediction.py --config config/DIN_microlens_mmctr_tuner_config_01 --expid <experiment_id> --gpu -1
   ```
7. Remplacer l'en-tête du fichier `prediction.csv` par `ID,Task1&2`, puis envoyer le `.zip`
   sur Codabench (onglet *My Submissions*, phase *Never-End Research Phase #2*).

## 7. Contenu du dépôt

| Élément | Rôle |
|---|---|
| `make_small.py` | Création de l'échantillon d'entraînement |
| `make_embeddings.py` | Task 1 : PCA texte + image, embeddings 128D |
| `config/` | Configuration du modèle et des données |
| `src/` | Code du modèle DIN et du chargement des données (baseline) |
| `run_param_tuner.py`, `run_expid.py`, `prediction.py` | Entraînement et prédiction (baseline) |
| `results/` | Résultats chiffrés et résumé graphique |

## 8. Pistes d'amélioration

- Entraîner sur toutes les données (GPU requis, par exemple Kaggle).
- Répéter chaque essai avec plusieurs graines pour mesurer la variabilité de l'AUC.
- Comparer d'autres méthodes de réduction ou de fusion que la PCA (autoencodeur, projection
  apprise).
- Tester une modification plus légère du modèle que la couche Transformer, par exemple la
  taille du MLP.

## Références

- Challenge EReL@MIR 2025, MMCTR : https://erel-mir.github.io/challenge/mmctr-track2/
- Baseline reczoo : https://github.com/reczoo/WWW2025_MMCTR_Challenge
- FuxiCTR : https://github.com/reczoo/FuxiCTR
- Ni et al., *A Content-Driven Micro-Video Recommendation Dataset at Scale*, arXiv 2023 (MicroLens).
