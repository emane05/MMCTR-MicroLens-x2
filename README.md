# MM-CTR Challenge : embeddings multimodaux et prédiction de clic (MicroLens_1M_x2)

Travail réalisé pour la tâche 1 & 2 (optimisation en cascade) du Multimodal CTR Prediction Challenge (WWW 2025 EReL@MIR).
Auteure : Imane Boujaj, Master BDSI, FSDM Fès.

- Vidéo de présentation : *(à ajouter : lien)*
- Résumé graphique : *(à ajouter : lien)*

## Problème
Prédire la probabilité qu'un utilisateur clique sur une micro-vidéo proposée, à partir de ses 50 dernières vidéos vues. Métrique : AUC.
Données : 6 155 540 lignes d'entraînement, 340 220 de validation, 343 025 de test (20 % de clics).

## Méthode : deux modèles entraînés séparément
1. **Modèle A (tâche 1), encodeur d'embeddings.** Entrées : texte (vecteurs BERT fournis), image (vecteurs CLIP-RN50 fournis), titre chinois (BGE-M3, modèle open source utilisé tel quel, non entraîné), tags (vecteurs appris). Chaque source est projetée en 256 nombres (64 pour les tags), fusionnée, puis réduite à 128 nombres normalisés. Apprentissage contrastif (perte InfoNCE symétrique, température 0,07, lots de 2048) sur des paires de vidéos qui vont ensemble : clics du train (1 231 108 paires) et vidéos consécutives des historiques du train (3 M tirées à chaque passe, 30 passes). AdamW (lr 1e-3, weight decay 1e-4), décroissance en cosinus.
2. **Modèle B (tâche 2), prédiction du clic.** Représentation d'une vidéo (identifiant appris + embedding du modèle A gelé + tags), attention sur l'historique (avec le temps écoulé), 3 couches de croisement DCN-v2, réseau final et sigmoïde. Perte BCE, Adam (lr 1e-3, weight decay 1e-6, OneCycle), lots de 4096, 6 passes, taille des vecteurs d = 96, dropout 0,2.

Le modèle A n'utilise que le jeu d'entraînement. La validation sert à mesurer l'AUC et à choisir la meilleure passe ; le test sert uniquement à prédire. Aucune donnée externe.

## Résultats

| Étape | Changement | AUC validation | AUC officielle (Codabench) |
|---|---|---|---|
| 0 | Cartes fournies par les organisateurs (baseline) | 0,7490 | 0,7512 |
| 1 | Mes embeddings, 5 passes, paires de clics | 0,7845 | 0,7864 |
| 2 | 15 passes + paires consécutives (tirage naïf) | 0,8068 | non soumis |
| 3 | Tirage corrigé, 4,2 M de paires, 30 passes | 0,8217 | non soumis |
| 4 | + titre chinois (BGE-M3) | 0,8248 | non soumis |
| 5 | Modèle B plus grand (d = 96, 3 couches) | 0,8265 | **0,8269** |

Les étapes 0 et 1 ont été réalisées dans une session précédente : elles ne figurent pas dans le notebook fourni.
Deux essais complémentaires, non soumis donc mesurés en validation seulement : weight decay 1e-5 (0,8300) et fenêtre de 3 vidéos avec lots de 4096 pour l'encodeur (0,8305, soit +0,0005 : pas de gain mesurable).

## Reproduire
Environnement : Kaggle (GPU T4 x2, Internet activé). Données : `modelscope download --dataset reczoo/MicroLens_1M_x2`.
Exécuter le notebook `notebook/mm_ctr_notebook.ipynb` dans l'ordre. Les calculs GPU ne sont pas totalement déterministes : des écarts de l'ordre de 0,001 sont possibles.

## Limites
Un seul entraînement par réglage (les écarts de moins de 0,002 sont dans le bruit) ; ablations du modèle B incomplètes ; l'historique est supposé trié du plus ancien au plus récent.

## Licence
MIT (voir `LICENSE`).
