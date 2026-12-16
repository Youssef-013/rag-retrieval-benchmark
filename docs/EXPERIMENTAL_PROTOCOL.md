# Protocole expérimental — Exercice 5

Master 2 ISI, FSSM · Alaoui Youssef · 2026–2027.

**Statut : Ground Truth approuvé et figé par Alaoui Youssef le 2026-12-16T22:52:52+00:00.**
Les contrôles automatiques valident la structure, les empreintes et les extraits,
pas la justesse sémantique ou l'exhaustivité du jugement humain.

## Objectif et périmètre

Préparer une comparaison du chunking et des embeddings sur un même corpus et
un même jeu de questions. Cet exercice ne lance aucune recherche FAISS,
n'encode aucune question ou document, ne charge aucun modèle et ne calcule
aucune Precision, aucun Recall ou MRR. La validation finale avec
`--require-reviewed` contrôle aussi les index existants en lecture seule.
Le notebook utilise `check_indexes=False` pour inspecter les annotations sans
relire les index. Aucun résultat des exercices précédents n’est modifié.

## Entrées figées et matrice

`configs/experiments.json` fixe les chemins et SHA-256 du corpus nettoyé,
des questions et des configurations de chunking, embeddings et retrieval.
Un changement, même de formatage, est détecté : les entrées utilisées doivent
correspondre exactement aux octets enregistrés. Les index restent ceux de
l'exercice 4, avec leurs métadonnées et fichiers d'IDs ordonnés.

La matrice principale est le produit C3, W3, S3, P1 × minilm, e5, bge_m3 :

| Expérience | Chunking | Modèle |
| --- | --- | --- |
| E01 | C3 | minilm |
| E02 | C3 | e5 |
| E03 | C3 | bge_m3 |
| E04 | W3 | minilm |
| E05 | W3 | e5 |
| E06 | W3 | bge_m3 |
| E07 | S3 | minilm |
| E08 | S3 | e5 |
| E09 | S3 | bge_m3 |
| E10 | P1 | minilm |
| E11 | P1 | e5 |
| E12 | P1 | bge_m3 |

C3 : 500 caractères, overlap 100 ; W3 : 100 mots, overlap 20 ;
S3 : 5 phrases, overlap 1 ; P1 : maximum 1000 caractères, overlap 0,
regroupement des petits paragraphes et subdivision des longs selon les règles
existantes. Les unités ne sont pas interchangeables entre techniques.

Les 27 configurations complémentaires E13–E39 sont le produit de
C1, C2, C4, W1, W2, W4, S1, S2, S4 × les mêmes trois modèles. Elles explorent
la sensibilité aux paramètres fixés à l'exercice 2, sans sélection a posteriori.
Les deux groupes sont disjoints et couvrent exactement les 39 paires déjà
indexées. Chaque paire et chaque ID d'expérience sont uniques.

## Variables expérimentales et contrôles

Variables comparées : technique/paramètres de chunking et modèle d'embedding.
Variables contrôlées pour toutes les expériences :

- Le même `corpus.json` (15 documents) et les mêmes 20 questions UTF-8, figés par empreinte.
- K=5, `IndexFlatIP`, produit scalaire sur vecteurs L2 normalisés float32.
- Le pipeline existant : CPU, 4 threads, batch 16, cache local et accès hors ligne.
- Le même texte brut de question ; les préfixes sont adaptés au modèle conformément aux configurations : E5 `query: ` pour les questions et `passage: ` pour les documents ; préfixes vides pour MiniLM et BGE-M3.
- Les mêmes annotations documentaires, indépendantes du découpage et du modèle.

Les dimensions (384/768/1024), tokenizers et limites de contexte
(256/512/8192 tokens) sont propres aux modèles, pas des variables maintenues
égales. Les éventuelles troncatures déjà mesurées à l'exercice 3 restent une
limite de comparaison ; aucune correction, renormalisation ou nouvelle
vectorisation n'est effectuée ici. Les références et réponses attendues ne
seront pas incluses dans le texte des requêtes.

## Construction des annotations sans classement de recherche

Les 20 questions ont été rédigées à partir des textes effectivement présents
dans le corpus nettoyé. Les passages ont été sélectionnés avant toute
vérification des index, sans lecture des chunks ni consultation de classement,
score FAISS ou démonstration de retrieval pour fabriquer les annotations.
Les réponses de référence sont des reformulations justifiées par ces passages,
dont la cohérence a été relue par l’utilisateur ; ce ne sont pas des réponses produites par un modèle
exécuté par le projet.

Chaque question possède un ID, une catégorie, son texte, une réponse de référence
et une liste de passages. Chaque passage conserve un `reference_id` unique,
`document_id`, les métadonnées source complètes (dont URL, révision, licence et
attribution), le texte exact et les offsets `start_char/end_char`, fin exclusive,
dans le document nettoyé. Les positions comptent des caractères Unicode Python,
pas des octets ou tokens. Aucun ID de chunk, modèle, rang ou score ne fait
partie d'une référence.

Les 40 références couvrent les 15 documents. Les cinq questions de combinaison
ont au moins deux références chacune. Un même passage peut étayer des questions
différentes ; les observations ne sont donc pas toutes indépendantes. Les
doublons d'ID de référence et les passages strictement dupliqués au sein d'une
même question sont refusés par le validateur. L'exhaustivité des passages
pertinents n'est pas prouvée : c'est un point de la révision manuelle.

## Affinement des passages de preuve

Les 20 questions, réponses et catégories sont conservées. Leur cohérence
sémantique et les 40 passages ont été approuvés explicitement par Alaoui
Youssef après relecture assistée (`manual_review.status = approved`). Les unités de preuve sont des
phrases ou propositions exactes centrées sur un élément de réponse, avec le
contexte utile à leur interprétation. Aucun plafond de longueur lié à une
configuration de chunks n’est imposé. Les positions ont été recalculées dans
`corpus.json` ; les métadonnées et le corpus sont inchangés.

R002 sépare définition et capacité d’apprentissage ; R003 sépare architecture
et représentations ; R006 sépare sélection des voisins et vote, sans la remarque
sur la normalisation ; R009 sépare entraînement, optimisation et prédiction ;
R010 sépare décision, retour de l’environnement et amélioration de la politique.
Les anciens IDs désignent le premier extrait conservé ; les subdivisions
reçoivent de nouveaux IDs. Les exemples secondaires et formules non nécessaires
à la réponse ont été retirés. Le tableau donne la liste finale par question.

## Les 20 questions (5 par catégorie)

| ID | Catégorie | Question | Références |
| --- | --- | --- | --- |
| Q01 | définition | Qu'appelle-t-on intelligence artificielle et quelles tâches peut-elle accomplir ? | R001 |
| Q02 | définition | Qu'est-ce que l'apprentissage automatique et à partir de quoi les ordinateurs apprennent-ils ? | R002, R026 |
| Q03 | définition | Qu'est-ce que l'apprentissage profond et quel type de représentations apprend-il ? | R003, R027 |
| Q04 | définition | Qu'est-ce qu'un réseau de neurones artificiels et quelle est son inspiration initiale ? | R004 |
| Q05 | définition | Quel est l'objectif du traitement automatique des langues et quelles disciplines mobilise-t-il ? | R005, R028 |
| Q06 | fonctionnement | Comment la méthode k-NN attribue-t-elle une classe à une nouvelle entrée ? | R006, R029 |
| Q07 | fonctionnement | Comment une forêt aléatoire combine-t-elle les prédictions de ses arbres pour classer une observation ? | R007, R030 |
| Q08 | fonctionnement | Quelles étapes l'algorithme classique des k-moyennes répète-t-il jusqu'à convergence ? | R008, R031 |
| Q09 | fonctionnement | Quelles sont les deux phases habituelles de l'apprentissage automatique ? | R009, R032, R033 |
| Q10 | fonctionnement | Comment un agent d'apprentissage par renforcement utilise-t-il les récompenses et les pénalités ? | R010, R034, R035 |
| Q11 | information précise | Quelle méthode estime souvent une régression linéaire et quelle autre approche est citée ? | R011, R036 |
| Q12 | information précise | Pour quel type de classification la régression logistique est-elle principalement utilisée ? | R012 |
| Q13 | information précise | Dans les SVM, comment appelle-t-on les échantillons les plus proches de la frontière de séparation ? | R013 |
| Q14 | information précise | Comment appelle-t-on les extrémités des branches d'un arbre de décision où se situent les décisions possibles ? | R014 |
| Q15 | information précise | Quelle valeur la régression k-NN attribue-t-elle à un objet ? | R015 |
| Q16 | combinaison d'informations | Quelle différence entre apprentissage supervisé et non supervisé concerne les données et l'objectif d'apprentissage ? | R016, R017, R037 |
| Q17 | combinaison d'informations | Quels objectifs distinguent la régression linéaire de la régression logistique dans les définitions du corpus ? | R018, R019 |
| Q18 | combinaison d'informations | Comment diffèrent la décision de classification par k-NN et le choix de la frontière de séparation d'un SVM ? | R020, R021, R038 |
| Q19 | combinaison d'informations | En reliant les définitions des réseaux neuronaux et de l'apprentissage profond, quelle inspiration a le système employé et que permettent ses nombreuses couches ? | R022, R023, R039 |
| Q20 | combinaison d'informations | Quels signaux guident respectivement l'apprentissage supervisé et l'apprentissage par renforcement ? | R024, R025, R040 |

Les réponses et textes exacts sont consultables dans
`data/annotations/questions.json` et dans les sorties du notebook
`notebooks/05_experiments.ipynb`. La catégorie « combinaison d'informations »
requiert de rapprocher plusieurs éléments ; elle n'exige pas qu'ils tiennent
dans un unique chunk.

## Règle future de pertinence : couverture documentaire d'au moins 50 %

Cette règle est spécifiée seulement ; elle n'est ni appliquée ni évaluée ici.
Pour un chunk c et une référence r du **même document** :

```text
intersection = max(0, min(c.end_char, r.end_char) - max(c.start_char, r.start_char))
longueur_reference = r.end_char - r.start_char
couverture = intersection / longueur_reference
correspondance si couverture >= 0.50
```

La borne de 50 % est inclusive ; les offsets sont à fin exclusive. Pour éviter
les ambiguïtés d'arrondi, le futur test peut être exprimé comme
`2 * intersection >= longueur_reference`. La couverture est rapportée à la
longueur du passage de référence, pas à celle du chunk. Un document différent
ne correspond pas, même si le texte est similaire.

La condition est examinée pour chaque paire chunk/référence individuellement.
Des chunks chacun sous le seuil ne sont pas fusionnés pour le franchir.
Un chunk sera considéré pertinent s'il couvre au moins une référence à ce
seuil ; il peut en couvrir plusieurs. Pour le futur Recall, une référence est
comptée **au plus une fois par question**, par son `reference_id`, même si
plusieurs chunks en chevauchement la couvrent. L'ensemble des références
couvertes par les cinq premiers résultats sert ainsi à dédupliquer les
références ; aucun calcul de Recall n'est réalisé à cet exercice.

Les questions à plusieurs références ne demandent pas qu'un seul chunk couvre
tous les passages. Leur couverture complète peut nécessiter plusieurs chunks.
Le jugement par recouvrement est une approximation de la pertinence sémantique :
il peut considérer pertinent un extrait couvrant une partie non décisive du
passage, ou manquer une reformulation ailleurs. Le réviseur doit notamment
vérifier la précision et l'absence de références redondantes qui fausseraient
le futur dénominateur. Aucun seuil n'est ajusté à partir de résultats de recherche.


La longueur des annotations influence directement le seuil : un petit chunk
peut être incapable de couvrir la moitié d’un long passage, même s’il contient
l’information essentielle. Les preuves ont donc été raccourcies selon leur
sens, sans consulter les chunks ou classements. Inversement, un extrait trop
court ou privé de son contexte peut être couvert sans contenir la réponse
complète. Couvrir 50 % des caractères ne garantit pas de couvrir le fait décisif.

Subdiviser une preuve change le nombre de références et le futur dénominateur
du Recall : les unités ne sont ni pondérées par importance ni indépendantes.
Une question comportant plusieurs références n’aura pas nécessairement tous
ses éléments retrouvés à K=5. Des éléments voisins peuvent dépendre du même
contexte. Les frontières, le seuil conventionnel et les preuves manquantes
restent des limites du protocole ; cette révision ne démontre aucune amélioration
de retrieval et n’applique aucun appariement ou calcul de métriques.

## Validation humaine enregistrée et gel du Ground Truth

Alaoui Youssef a explicitement approuvé les 20 questions et les 40 passages
après relecture assistée du Ground Truth. L’approbation a été enregistrée à la
date réelle `2026-12-16T22:52:52+00:00` (UTC), dans `manual_review` :
`status = approved`, `reviewer = Alaoui Youssef`, `reviewed_at = 2026-12-16T22:52:52+00:00`.
Aucune question, réponse, référence, position ou métadonnée n’a été modifiée
lors de cette approbation. Seuls les champs de révision et l’empreinte SHA-256
du fichier d’annotations ont été actualisés dans les entrées figées.

L’approbation humaine confirme le jeu relu ; elle ne garantit ni l’exhaustivité
des preuves, ni l’indépendance des références, ni la pertinence sémantique d’un
recouvrement de 50 %. Le seuil reste conventionnel et sensible à la longueur
et à la subdivision des passages, comme détaillé ci-dessus. Il n’a pas été
ajusté sur des résultats de recherche. Aucune métrique n’a été calculée.

Le contrôle `--require-reviewed` exige désormais cette approbation signée.
Toute révision ultérieure du contenu doit faire l’objet d’une nouvelle
validation humaine et d’une mise à jour de l’empreinte, avant les expériences.
L’exercice 6 n’est pas exécuté dans cette finalisation.

## Commandes de validation (PowerShell, racine du projet)

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_experiments.py -v
.\.venv\Scripts\python.exe -m src.experiments validate --require-reviewed
.\.venv\Scripts\python.exe -m src.experiments validate --skip-indexes --require-reviewed
```

La deuxième commande vérifie les annotations approuvées, les empreintes, la
matrice et les 39 index existants, sans recherche ni chargement de modèle.
La dernière effectue uniquement les contrôles structurels et indique zéro
index vérifié ; elle ne remplace pas la validation complète.

Le notebook exécute la validation structurelle avec `check_indexes=False` et
`require_reviewed=True`, puis expose les questions, réponses, références,
l’approbation et les limites de la règle future. Les tests utilisent des
annotations synthétiques, des lectures d’index simulées et le corpus local
pour vérifier le jeu approuvé. Aucun calcul de pertinence n’est exécuté.

## Résultat de la validation finale

La commande `validate --require-reviewed` a réussi après enregistrement de
l’approbation : 20 questions, cinq par catégorie, 40 références exactes,
15 documents, matrice de 12 + 27 expériences, 39 index et 35 283 vecteurs.
Les dimensions contrôlées sont 384 (MiniLM), 768 (E5) et 1024 (BGE-M3).
Les 14 tests ciblés ont réussi. Le notebook a été réexécuté en validation
structurelle signée. Ces contrôles ne sont pas des mesures de qualité du
retrieval ; aucun encodage, recherche ou calcul de métriques n’a été lancé.
