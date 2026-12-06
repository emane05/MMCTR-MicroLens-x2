# Prédire si un utilisateur va cliquer sur une vidéo

**MM-CTR Challenge (WWW 2025 EReL@MIR) — jeu de données MicroLens_1M_x2 — tâche 1 & 2 en cascade**
Auteure : Imane Boujaj, Master BDSI, FSDM Fès (USMBA)

> **English summary.** We predict whether a user will click on a micro-video. A first model (contrastive encoder) learns a 128-number embedding per video from clicks, text, image, Chinese title and tags. A second model (attention + DCN-v2) reads these frozen embeddings and the user's 50-video history to output a click probability. Official AUC: **0.8269** (baseline 0.7512).

| | |
|---|---|
| Vidéo de présentation | *(à ajouter : lien)* |
| Résumé graphique | *(à ajouter : lien)* |
| Notebook | [`notebook/mm_ctr_notebook.ipynb`](notebook/mm_ctr_notebook.ipynb) |

**Sommaire :** résumé en une minute · le problème · les données · la méthode (schéma général, modèle A, modèle B) · les changements un par un · résultats · ce qui était fourni et ce que j'ai fait · règles du challenge · limites · reproduire · licence.

---

## Résumé en une minute

Sur une application de micro-vidéos, on propose une vidéo à un utilisateur et on veut prédire la **probabilité qu'il clique**. Pour cela :

1. Un **modèle A** transforme chaque vidéo en une « carte d'identité » de 128 nombres (un *embedding*). Deux vidéos qui plaisent aux mêmes personnes doivent avoir des cartes proches.
2. Un **modèle B** lit ces cartes et l'historique de l'utilisateur, et prédit le clic.

Les deux modèles sont entraînés **séparément**, comme l'exige le challenge. Mon score officiel passe de **0,7512** (baseline) à **0,8269** (AUC), surtout grâce à de meilleures cartes d'identité apprises à partir des clics.

---

## Le problème

- **Question :** l'utilisateur va-t-il cliquer sur la vidéo proposée ? (oui / non)
- **Métrique : l'AUC.** C'est la probabilité qu'un vrai clic reçoive un score plus élevé qu'un non-clic pris au hasard. 0,5 correspond au hasard, 1 à un modèle parfait.
- **Pourquoi l'AUC et pas l'accuracy ?** Seulement 20 % des lignes sont des clics. Un modèle qui répondrait toujours « pas de clic » aurait 80 % de réussite sans rien apprendre. L'AUC mesure plutôt la qualité du classement.

## Les données

| Jeu | Lignes | Rôle |
|---|---|---|
| Entraînement (`train`) | 6 155 540 | Apprendre les modèles |
| Validation (`valid`) | 340 220 | Mesurer l'AUC et choisir la meilleure passe (jamais utilisé pour apprendre) |
| Test (`test_unlabeled`) | 343 025 | Prédire (étiquettes cachées), puis envoi sur Codabench |

Chaque ligne contient l'utilisateur, la vidéo proposée, l'**historique** de ses 50 dernières vidéos vues (avec les dates), les niveaux de likes et de vues, et le clic (sauf dans le test). Il y a environ 91 700 vidéos. Pour chaque vidéo, les organisateurs fournissent aussi le texte (vecteurs BERT), l'image (vecteurs CLIP-RN50), les tags et le titre en chinois.

---

## La méthode

### Schéma général : deux modèles en cascade

```mermaid
flowchart LR
    A["Données des vidéos<br/>texte · image · titre chinois · tags"] --> B["Modèle A<br/>encodeur contrastif<br/>(tâche 1)"]
    B --> C["Embeddings<br/>128 nombres par vidéo<br/>(gelés)"]
    C --> D["Modèle B<br/>CTR : attention + DCN-v2<br/>(tâche 2)"]
    H["Historique de l'utilisateur<br/>50 vidéos"] --> D
    V["Vidéo proposée"] --> D
    D --> E["Probabilité de clic"]
    E --> F["Soumission Codabench"]
```

**Pourquoi cette cascade ?** C'est la règle du challenge, et c'est aussi ce qu'on fait en production : les cartes de toutes les vidéos sont calculées une seule fois, puis seul le petit modèle B tourne à chaque requête. Dans le modèle B, les cartes sont **gelées** : il ne les modifie pas.

### Modèle A : fabriquer la carte d'identité d'une vidéo (tâche 1)

```mermaid
flowchart TB
    T["Texte (BERT, fourni)"] --> T2["Normalisation + projection<br/>256 nombres"]
    I["Image (CLIP-RN50, fourni)"] --> I2["Normalisation + projection<br/>256 nombres"]
    C["Titre chinois (BGE-M3, non entraîné)"] --> C2["Normalisation + projection<br/>256 nombres"]
    G["Tags"] --> G2["Vecteurs appris, moyennés<br/>64 nombres"]
    T2 --> F["Concaténation : 832 nombres"]
    I2 --> F
    C2 --> F
    G2 --> F
    F --> M["Réseau de fusion<br/>512 neurones, GELU, dropout 0,1"]
    M --> O["Carte d'identité<br/>128 nombres, de longueur 1"]
```

**À quoi sert chaque source ?** Le texte (BERT) donne le sens du titre, l'image (CLIP) décrit la couverture, le titre chinois (BGE-M3, un modèle multilingue déjà entraîné, utilisé tel quel) apporte ce que BERT comprend mal, et les tags donnent les thèmes. Seuls les tags et le réseau de fusion sont appris par moi.

**Comment le modèle A apprend : l'apprentissage contrastif.** On ne lui dit pas « voici la bonne carte ». On lui donne des **paires de vidéos qui vont ensemble** et on lui demande de rapprocher leurs cartes, en éloignant celles de vidéos sans rapport.

```mermaid
flowchart LR
    P["Lot de 2048 paires<br/>(vidéo X, vidéo Y)"] --> E1["Modèle A"]
    E1 --> CX["Cartes des X"]
    E1 --> CY["Cartes des Y"]
    CX --> S["Similarité de chaque X<br/>avec tous les Y du lot"]
    CY --> S
    S --> L["Perte InfoNCE :<br/>chaque X doit retrouver son vrai Y"]
    L --> U["Mise à jour du modèle A"]
```

Les paires viennent **uniquement du jeu d'entraînement** :
- **1 231 108 paires de clics** : la vidéo cliquée et la dernière vidéo vue avant ;
- **3 millions de paires de vidéos consécutives**, tirées à nouveau à chaque passe dans les historiques (en évitant les cases vides), soit 4 231 108 paires par passe.

Réglages : 30 passes, lots de 2048, température 0,07, AdamW (taux d'apprentissage 1e-3, weight decay 1e-4), décroissance en cosinus.

### Modèle B : prédire le clic (tâche 2)

```mermaid
flowchart TB
    Q["Vidéo proposée"] --> R1["Représentation<br/>identifiant appris + carte gelée + tags"]
    H["50 vidéos de l'historique"] --> R2["Même représentation"]
    TM["Temps écoulé<br/>32 tranches"] --> AT
    R1 --> AT["Attention : un poids par vidéo de l'historique<br/>selon sa ressemblance avec la vidéo proposée et le temps écoulé"]
    R2 --> AT
    AT --> PO["Historique résumé<br/>moyenne pondérée"]
    R1 --> X["Concaténation<br/>vidéo, historique, produit, likes, vues"]
    PO --> X
    LV["Niveaux de likes et de vues"] --> X
    X --> D["3 couches de croisement DCN-v2"]
    D --> N["Réseau final : 256, 64, 1"]
    N --> S["Sigmoïde"]
    S --> O["Probabilité de clic"]
```

**Les quatre idées à retenir :**
1. **Décrire la vidéo** : identifiant appris + carte du modèle A (gelée) + tags, fusionnés.
2. **L'attention** : une vidéo de l'historique compte davantage si elle ressemble à la vidéo proposée et si elle est récente. L'historique est résumé par une moyenne pondérée de ces poids.
3. **DCN-v2** : chaque couche calcule `x0 · (W x) + x` et crée des interactions entre les informations (vidéo, historique, likes, vues).
4. **Prédire** : un petit réseau puis une sigmoïde donnent la probabilité. Perte BCE (entropie croisée binaire), qui pénalise les mauvaises probabilités.

Réglages finaux : taille des vecteurs d = 96, 3 couches DCN-v2, dropout 0,2, Adam (taux d'apprentissage 1e-3, weight decay 1e-6, planning OneCycle), lots de 4096, 6 passes, précision mixte (FP16). À chaque passe, l'AUC est mesurée sur la validation et la meilleure passe est conservée.

---

## Les changements, un par un

```mermaid
flowchart LR
    S0["0. Cartes fournies<br/>AUC 0,749"] --> S1["1. Mes cartes, 5 passes<br/>AUC 0,7845"]
    S1 --> S2["2. 15 passes + paires consécutives<br/>AUC 0,8068"]
    S2 --> S3["3. Tirage corrigé, 30 passes<br/>AUC 0,8217"]
    S3 --> S4["4. + titre chinois<br/>AUC 0,8248"]
    S4 --> S5["5. Modèle B plus grand<br/>AUC 0,8265"]
```

| # | Changement | Pourquoi | AUC validation | AUC officielle |
|---|---|---|---|---|
| 0 | Cartes fournies par les organisateurs | Point de départ pour mesurer ce que chaque idée apporte | 0,7490 | 0,7512 |
| 1 | Mes propres cartes, apprises sur les clics (5 passes, 1,2 M de paires) | Les cartes fournies décrivent le contenu, pas *qui regarde quoi* | 0,7845 | 0,7864 |
| 2 | 15 passes, learning rate décroissant, paires consécutives ajoutées | Plus de données et plus d'apprentissage. Défaut découvert ensuite : le tirage tombait souvent dans les cases vides, il ne restait qu'environ 312 000 paires utiles | 0,8068 | non soumis |
| 3 | Tirage corrigé (positions réelles seulement), 4,2 M de paires, 30 passes | Beaucoup plus de paires utiles pour rapprocher les vidéos liées | 0,8217 | non soumis |
| 4 | Ajout du titre chinois (BGE-M3) | BERT comprend surtout l'anglais, alors que beaucoup de titres sont en chinois | 0,8248 | non soumis |
| 5 | Modèle B plus grand : d = 96, 3 couches DCN-v2 (au lieu de 64 et 2) | Plus de capacité pour représenter les interactions | 0,8265 | **0,8269** |

Les étapes 0 et 1 ont été réalisées dans une session précédente : elles ne figurent pas dans le notebook fourni, qui commence à l'étape 2.

---

## Résultats

Échelle de l'AUC de validation (l'axe commence à 0,70) :

```
Cartes fournies (baseline)       0.7490  ██████████████
v1 : mes premières cartes        0.7845  ████████████████████████
v2 : 15 passes                   0.8068  ███████████████████████████████
v3 : tirage corrigé, 30 passes   0.8217  ███████████████████████████████████
v4 : + titre chinois             0.8248  ████████████████████████████████████
v4 + modèle B plus grand         0.8265  ████████████████████████████████████
```

**Ce que montrent les résultats :**
- Le score officiel passe de **0,7512 à 0,8269**.
- D'après l'ordre de mes essais, environ **94 % du gain** vient des embeddings (de 0,7490 à 0,8248). Ce découpage dépend de l'ordre des essais : ce n'est pas une ablation propre.
- Les trois premiers changements (les cartes) apportent le plus ; le titre chinois et la taille du modèle B apportent de petits gains.
- La validation et le score officiel sont très proches (0,7490 / 0,7512, 0,7845 / 0,7864, 0,8265 / 0,8269 : écart d'au plus 0,002). Il n'y a donc pas de fuite de données apparente.

**Essais complémentaires, non soumis (donc mesurés en validation uniquement) :** un weight decay de 1e-5 pour le modèle B (0,8300), puis une fenêtre de 3 vidéos et des lots de 4096 pour l'encodeur (0,8305, soit +0,0005 : pas de gain mesurable, l'encodeur a atteint un plateau). Ils ne figurent pas dans le notebook.

---

## Ce qui était fourni et ce que j'ai fait

| Élément | Fourni ? | Rôle |
|---|---|---|
| Données (train, validation, test) | Oui | Apprentissage et évaluation |
| Vecteurs BERT (texte) et CLIP-RN50 (image) | Oui | Entrées du modèle A |
| Cartes d'origine de 128 nombres | Oui | Baseline uniquement |
| BGE-M3 (titre chinois) | Modèle open source déjà entraîné | Exécuté tel quel, non entraîné |
| **Modèle A** (encodeur contrastif, vecteurs de tags) | **Non : j'ai construit et entraîné** | Fabriquer les cartes |
| **Modèle B** (attention, DCN-v2, réseau final) | **Non : j'ai construit et entraîné** | Prédire le clic |
| Tirage des paires, essais, choix des réglages | **Non : mon travail** | Améliorer les scores |

**Utilisation des données :** le modèle B s'entraîne sur toutes les lignes du jeu d'entraînement. Le modèle A utilise tous les clics du jeu d'entraînement et un échantillon aléatoire de paires tirées des historiques d'entraînement. La validation sert uniquement à mesurer et à choisir la meilleure passe. Le test sert uniquement à prédire.

## Respect des règles du challenge

- ✅ Deux modèles entraînés séparément (cascade), sans entraînement de bout en bout.
- ✅ Un seul réseau de neurones pour prédire le clic (pas d'arbres, pas d'ensemble).
- ✅ Aucune donnée externe ; modèle open source (BGE-M3) utilisé uniquement pour extraire des embeddings.
- ✅ Aucune ligne de validation ou de test n'est utilisée pour entraîner le modèle A.

## Limites

- **Un seul entraînement par réglage :** les écarts de moins de 0,002 sont dans le bruit.
- **Ablations incomplètes :** les contributions du temps, de DCN-v2 et des tags dans le modèle B n'ont pas été isolées.
- **Hypothèse non vérifiée :** l'historique est supposé trié du plus ancien au plus récent (cases vides à gauche).
- Les calculs sur GPU ne sont pas totalement déterministes : des écarts de l'ordre de 0,001 sont possibles entre deux exécutions.

**Pistes :** attention multi-têtes sur l'historique, plusieurs graines aléatoires, davantage de sources d'information dans l'encodeur.

---

## Reproduire

**Environnement :** Kaggle, GPU T4 x2, Internet activé.

1. Importer `notebook/mm_ctr_notebook.ipynb` dans Kaggle (*File → Import Notebook*).
2. Le notebook télécharge les données (`modelscope download --dataset reczoo/MicroLens_1M_x2`), puis les décompresse.
3. Exécuter les cellules dans l'ordre : préparation des données, titre chinois (BGE-M3), encodeur (modèle A), puis modèle B.
4. Durées indicatives sur GPU : environ 2 minutes pour le titre chinois, 10 à 25 minutes pour un encodeur, environ 9 minutes pour le modèle B.

```
.
├── README.md
├── LICENSE
├── requirements.txt
└── notebook/
    └── mm_ctr_notebook.ipynb
```

## Licence

MIT (voir `LICENSE`).
