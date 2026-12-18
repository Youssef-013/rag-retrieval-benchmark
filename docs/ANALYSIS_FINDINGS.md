# Exercice 7 — Analyse et interprétation des résultats

Master 2 ISI, FSSM · Alaoui Youssef · 2026–2027.

## Périmètre et intégrité

Cette analyse utilise uniquement les cinq CSV existants :
`evaluation_summary.csv`, `evaluation_results.csv`, `chunking_statistics.csv`,
`embedding_statistics.csv` et `retrieval_timings.csv`, dans `results/metrics/`.
Les configurations JSON figées servent à contrôler les correspondances.
Aucun CSV source n’est modifié ; aucun modèle, embedding ou index n’est chargé,
et aucune recherche ou génération de réponse n’est exécutée.

`src/analysis.py` vérifie 39 paires uniques, 12 principales et 27 complémentaires,
780 lignes par question, cinq questions par catégorie/configuration, les bornes
[0,1], les dénominateurs de référence et les moyennes macro. Les nombres de chunks,
dimensions, tailles float32, proportions de troncature et temps sont recoupés
entre les fichiers. Les empreintes SHA-256 des cinq CSV sont conservées dans
`results/analysis/analysis_summary.json`. La provenance des PNG est enregistrée
séparément dans `figure_manifest.json`, avec la version de Matplotlib et le
hachage du code d’analyse.

## Techniques de chunking : E5 fixé

Les quatre techniques principales sont comparées avec le même modèle E5,
les mêmes 20 questions et K=5. Les paramètres et unités restent différents :
C3 = 500 caractères, overlap 100 ; W3 = 100 mots, overlap 20 ; S3 = 5 phrases,
overlap 1 ; P1 = paragraphes regroupés/subdivisés, maximum 1000 caractères,
sans overlap. La comparaison décrit ces configurations, pas un effet pur de
la frontière linguistique indépendamment de la taille ou du nombre de chunks.

| Configuration | Precision@5 | Recall@5 | MRR | Chunks |
| --- | --- | --- | --- | --- |
| C3 | 0.2100 | 0.8000 | 0.7042 | 1176 |
| W3 | 0.2500 | 0.9167 | 0.7750 | 879 |
| S3 | 0.2800 | 0.9333 | 0.7683 | 693 |
| P1 | 0.2100 | 0.8500 | 0.8142 | 610 |

S3 a la meilleure Precision et le meilleur Recall de cette comparaison. P1 a
le meilleur MRR (0,8142 contre 0,7683 pour S3), malgré un Recall plus faible.
Retrouver rapidement une première preuve et couvrir toutes les références
sont donc des objectifs distincts. S3 utilise 693 chunks, contre 1176 pour C3.

## Modèles d’embedding : S3 fixé

| Modèle | Precision@5 | Recall@5 | MRR | Recherche FAISS moyenne (ms) |
| --- | --- | --- | --- | --- |
| minilm | 0.2000 | 0.7333 | 0.6125 | 0.0778 |
| e5 | 0.2800 | 0.9333 | 0.7683 | 0.1311 |
| bge_m3 | 0.2600 | 0.9083 | 0.7683 | 0.1861 |

À S3 fixé, E5 obtient les plus hauts scores de Precision et Recall ; E5 et
BGE-M3 ont le même MRR. MiniLM est plus rapide dans cette mesure de recherche,
mais ses scores sont plus faibles. Les modèles changent simultanément de
dimension, tokenizer, entraînement et contexte maximal ; ces résultats ne
permettent pas d’attribuer l’écart à un seul mécanisme.

## Classements des 39 configurations

Les classements utilisent les moyennes macro de l’exercice 6. Les ex æquo sont
traités avec une tolérance de 1e-12 ; l’ID ordonne seulement leur affichage,
sans les départager scientifiquement. Les rangs sont de compétition : 1, 1, 3.
Les classements complets figurent dans le notebook et le JSON d’analyse.

### precision_at_5 — cinq premières configurations

| Rang | Expérience | Modèle | Configuration | Score |
| --- | --- | --- | --- | --- |
| 1 | E08 | e5 | S3 | 0.2800 |
| 2 | E39 | bge_m3 | S4 | 0.2700 |
| 3 | E09 | bge_m3 | S3 | 0.2600 |
| 4 | E05 | e5 | W3 | 0.2500 |
| 4 | E06 | bge_m3 | W3 | 0.2500 |

### recall_at_5 — cinq premières configurations

| Rang | Expérience | Modèle | Configuration | Score |
| --- | --- | --- | --- | --- |
| 1 | E30 | bge_m3 | W4 | 0.9667 |
| 1 | E39 | bge_m3 | S4 | 0.9667 |
| 3 | E08 | e5 | S3 | 0.9333 |
| 3 | E32 | e5 | S1 | 0.9333 |
| 3 | E33 | bge_m3 | S1 | 0.9333 |

### mrr — cinq premières configurations

| Rang | Expérience | Modèle | Configuration | Score |
| --- | --- | --- | --- | --- |
| 1 | E36 | bge_m3 | S2 | 0.8600 |
| 2 | E32 | e5 | S1 | 0.8225 |
| 3 | E20 | e5 | C4 | 0.8167 |
| 4 | E11 | e5 | P1 | 0.8142 |
| 5 | E30 | bge_m3 | W4 | 0.8042 |

La meilleure Precision est E5/S3 (0,2800). Les meilleurs Recalls sont
BGE-M3/W4 et BGE-M3/S4 (0,9667). Le meilleur MRR est BGE-M3/S2 (0,8600).
Il n’existe donc pas de vainqueur unique pour tous les objectifs.

## Influence de l’overlap à taille paramétrée fixe

Les différences ci-dessous sont **après moins avant**, en unités de score,
pas en pourcentages relatifs. C2/C3, W2/W3 et S2/S3 conservent leur taille
paramétrée et changent l’overlap. Le nombre de chunks augmente d’environ 24 %,
ce qui augmente le stockage des vecteurs à dimension fixe. La taille moyenne
réalisée et la position des frontières changent également.

| Modèle | Avant → après | Δ Precision | Δ Recall | Δ MRR | Chunks avant | Chunks après |
| --- | --- | --- | --- | --- | --- | --- |
| minilm | C2 → C3 | -0.0100 | -0.0333 | -0.0283 | 948 | 1176 |
| e5 | C2 → C3 | 0.0100 | 0.0167 | 0.0333 | 948 | 1176 |
| bge_m3 | C2 → C3 | 0.0200 | 0.0250 | 0.0233 | 948 | 1176 |
| minilm | W2 → W3 | 0.0300 | 0.1083 | 0.1108 | 708 | 879 |
| e5 | W2 → W3 | 0.0200 | 0.0667 | -0.0167 | 708 | 879 |
| bge_m3 | W2 → W3 | 0.0200 | 0.0583 | 0.0208 | 708 | 879 |
| minilm | S2 → S3 | -0.0100 | -0.0667 | 0.0033 | 559 | 693 |
| e5 | S2 → S3 | 0.0300 | 0.0000 | -0.0333 | 559 | 693 |
| bge_m3 | S2 → S3 | 0.0200 | -0.0083 | -0.0917 | 559 | 693 |

L’overlap n’améliore pas systématiquement les scores : avec E5, S2 → S3
laisse le Recall inchangé, améliore la Precision de 0,03 et diminue le MRR
de 0,0333. Avec MiniLM, C2 → C3 et S2 → S3 diminuent le Recall. Les conclusions
restent conditionnées au modèle, aux frontières, aux annotations et à K=5.

## Influence de la taille

Les contrastes à overlap nul isolent le paramètre de taille à l’intérieur
d’une technique : C1 → C2 (200 → 500 caractères), W1 → W2 (50 → 100 mots),
S1 → S2 (3 → 5 phrases). Ils n’isolent pas tous les effets du pipeline : le
nombre de vecteurs, les frontières, la troncature et la couverture changent.

| Modèle | Avant → après | Δ Precision | Δ Recall | Δ MRR |
| --- | --- | --- | --- | --- |
| minilm | C1 → C2 | 0.0400 | 0.2333 | 0.0775 |
| e5 | C1 → C2 | 0.0100 | 0.1750 | 0.0125 |
| bge_m3 | C1 → C2 | 0.0500 | 0.3000 | 0.1667 |
| minilm | W1 → W2 | -0.0100 | -0.0917 | -0.1050 |
| e5 | W1 → W2 | 0.0200 | 0.1167 | 0.0333 |
| bge_m3 | W1 → W2 | 0.0500 | 0.1583 | 0.0442 |
| minilm | S1 → S2 | 0.0700 | 0.2417 | 0.0675 |
| e5 | S1 → S2 | 0.0100 | 0.0000 | -0.0208 |
| bge_m3 | S1 → S2 | 0.0000 | -0.0167 | 0.0708 |

L’augmentation de taille aide le Recall dans les trois cas C1 → C2, mais pas
uniformément pour les mots ou phrases. Avec E5, S1 → S2 conserve le Recall et
diminue le MRR. Les comparaisons C3 → C4, W3 → W4 et S3 → S4 sont également
exposées dans le notebook : elles changent **taille et overlap ensemble**.
Elles ne doivent pas être interprétées comme un effet isolé de la taille.

## Troncature et qualité : corrélation sans causalité

Le taux est la proportion de chunks dont le tokenizer a retiré des tokens,
mesurée à l’exercice 3 ; ce n’est pas une proportion de références ni de
requêtes tronquées. Les corrélations de Pearson ci-dessous portent sur les
configurations sauvegardées ; aucune expérience de troncature n’est ajoutée.

| Modèle/regroupement | Configurations | Pearson troncature–Recall |
| --- | --- | --- |
| minilm | 13 | 0.3331 |
| e5 | 13 | 0.1029 |
| bge_m3 | 13 | non défini |
| pooled | 39 | -0.2254 |

Le regroupement des 39 points a un coefficient négatif (-0,2254), alors que les
coefficients internes à MiniLM (0,3331) et E5 (0,1029) sont positifs. Le signe
est sensible au regroupement : cela interdit une lecture causale naïve. Pour
BGE-M3, le coefficient est **non défini**, car ses 13 taux sont nuls ; il ne
vaut pas zéro. Le modèle, la taille des chunks et le nombre de vecteurs sont
notamment confondus. Des grands chunks peuvent à la fois être tronqués et
couvrir davantage d’une référence selon le critère de positions source.
La pertinence est calculée sur le chunk complet, même si une partie de son
texte n’a pas été vue par l’encodeur. Un chunk non tronqué ne garantit pas sa
pertinence. Les points superposés à 0 % sur la figure ne sont pas déplacés
artificiellement.

## Compromis qualité, latence, stockage et encodage

Les six exemples suivants illustrent des objectifs différents ; le JSON et
le notebook présentent les coûts des 39 configurations.

| Configuration | Recall | MRR | Vecteurs (MiB) | Recherche (ms) | Encodage corpus (s) | Encodage 20 requêtes (s) |
| --- | --- | --- | --- | --- | --- | --- |
| e5/S3 | 0.9333 | 0.7683 | 2.0303 | 0.1311 | 312.8196 | 0.8602 |
| e5/P1 | 0.8500 | 0.8142 | 1.7871 | 0.0910 | 249.3169 | 0.8602 |
| bge_m3/W4 | 0.9667 | 0.8042 | 1.7227 | 0.1712 | 588.4274 | 3.0596 |
| e5/S1 | 0.9333 | 0.8225 | 2.7129 | 0.2551 | 288.8059 | 0.8602 |
| bge_m3/S2 | 0.9167 | 0.8600 | 2.1836 | 0.1887 | 437.4951 | 3.0596 |
| bge_m3/S4 | 0.9667 | 0.7708 | 1.8164 | 0.1119 | 2520.0598 | 3.0596 |

Le stockage est celui des vecteurs float32 (`vectors_bytes / 2^20`), pas une
mesure totale du système : poids des modèles, index FAISS, textes et mémoire
vive sont exclus. Les tailles NPY réellement sauvegardées restent dans le JSON.

Les temps FAISS proviennent de l’appel de recherche seul, sans chargement,
encodage, calcul des métriques ou écritures. L’encodage des 20 requêtes est un
coût séparé, payé une fois par modèle dans l’exercice 6 et partagé entre ses
13 configurations. Ce n’est pas une latence interactive par question. Les
coûts d’encodage du corpus sont des mesures historiques de l’exercice 3 ; ils
ne sont pas recalculés et ne doivent pas être additionnés au temps d’une
requête. Les sessions et charges peuvent différer : aucun ratio temporel
observé ne prouve une cause architecturale. La variabilité des temps BGE-M3
n’est pas expliquée par une cause non mesurée.

## Recommandation pour le futur RAG

**E5/S3 (E08)** est recommandé comme point de départ pragmatique dans ce
protocole : Precision maximale parmi 39 (0,2800), Recall principal maximal
(0,9333), 693 chunks, environ 2,0303 MiB de vecteurs et 0,1311 ms de recherche
moyenne. À S3 fixé, il a un Recall supérieur à BGE-M3 et un temps d’encodage
mesuré des 20 requêtes inférieur (0,8602 s contre 3,0596 s), avec moins d’octets
de vecteurs. Il ne minimise pas tous les coûts et ne maximise pas le MRR.

Le critère de recommandation est rétrospectif : priorité au Recall, puis à la
Precision et au MRR au sein des 12 configurations principales préspécifiées.
Il ne s’agit pas d’une règle de sélection préenregistrée. E5/P1 est une option
si le premier rang et le volume de vecteurs priment dans cette matrice. Les
alternatives exploratoires E5/S1 (MRR 0,8225), BGE-M3/S2 (MRR 0,8600) et
BGE-M3/W4 ou S4 (Recall 0,9667) méritent un futur test indépendant. BGE-M3/S4
utilise même moins d’octets de vecteurs et a un temps FAISS observé inférieur
à E5/S3 ; E5/S3 n’est donc pas présenté comme dominant sur tous les axes.
Le choix final dépendra d’un objectif explicite et d’un nouveau jeu de questions.

## Limites du protocole

Seulement 20 questions françaises, 15 documents et 40 références, avec des
preuves partagées : les observations ne sont pas indépendantes. L’approbation
humaine ne garantit pas l’exhaustivité des annotations. La couverture de 50 %
des caractères ne garantit pas que le fait essentiel soit présent. Des longues
preuves peuvent pénaliser les petits chunks ; la subdivision change le poids
implicite des faits au Recall. La Precision peut récompenser plusieurs chunks
redondants, tandis que le Recall déduplique leurs références.

Les moyennes sont macro par question, et K reste fixé à 5. Les 27 configurations
complémentaires sont exploratoires sur les mêmes questions ; les maxima ne
prouvent pas une supériorité généralisable. Les temps de recherche sont très
courts, mesurés une fois, sans échauffement ni répétition contrôlée, avec un
ordre fixe : caches, charge et ordonnanceur peuvent influencer les durées,
sans que cette analyse en identifie la cause. Aucune significativité, stabilité
temporelle, qualité de réponse générée ou performance sur un autre corpus
n’est établie ici.

## Figures et reproduction

Les cinq PNG dans `results/figures/` sont produits par Matplotlib 3.10.9,
installé manuellement par l’utilisateur, à 300 dpi, avec backend `Agg`. Aucun
rendu Windows spécifique n’est utilisé. Ils sont portables vers Jupyter et
inclusibles dans LaTeX avec `\includegraphics`.

- `recall_by_chunking.png` : E5 fixé, C3/W3/S3/P1.
- `recall_by_embedding.png` : S3 fixé, trois modèles.
- `quality_vs_latency.png` : 39 points, Recall contre durée FAISS seule.
- `primary_metrics.png` : les trois métriques des 12 principales.
- `truncation_vs_recall.png` : association descriptive, avec superpositions à 0 %.

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -m src.analysis --tables-only
.\.venv\Scripts\python.exe -m src.analysis
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_analysis.py -v
.\.venv\Scripts\python.exe scripts/run_evaluation_notebook.py --notebook 07_analysis
```

Le notebook utilise la méthode Python de l’exercice 6, sans lancer de noyau
Jupyter ni créer de fichier de connexion Windows. Le script conserve par défaut
le notebook 06, et accepte explicitement le notebook 07 ; ses sorties incluent
les images PNG et les tableaux Markdown réels. Aucune dépendance n’est installée
par les scripts. Sans Matplotlib, `--tables-only` reste exécutable et les figures
attendent son installation manuelle.

## Vérifications finales

Les 12 tests ciblés ont réussi, y compris la génération réelle des cinq PNG.
Les neuf cellules de code du notebook ont été exécutées avec leurs sorties
Markdown et leurs cinq images embarquées, puis les figures ont été contrôlées
visuellement. Les SHA-256 des cinq CSV sont restés identiques à ceux enregistrés
au début de l’analyse ; le contrôle Git confirme leur absence de modification,
en tenant compte de la normalisation LF/CRLF sous Windows. Le Ground Truth,
le protocole figé et le notebook 06 n’ont pas été modifiés.
