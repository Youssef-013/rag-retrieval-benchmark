# Exercice 6 — Évaluation de la qualité du Retrieval

Master 2 ISI, FSSM · Alaoui Youssef · 2026–2027.

## Entrées, approbation et périmètre

Le protocole de l’exercice 5 fixe 20 questions françaises, cinq par catégorie,
40 passages de référence provenant des 15 documents, et 39 paires modèle/chunking.
Le Ground Truth a été approuvé explicitement par Alaoui Youssef ; sa date et
son statut sont conservés dans `data/annotations/questions.json`.

Chaque commande vérifie d’abord `manual_review.status == approved`, la présence
du réviseur et d’une date avec fuseau, les SHA-256 des cinq entrées figées,
les extraits exacts, leurs positions et les métadonnées. Un statut non approuvé
ou une empreinte modifiée bloque l’exécution, y compris la reprise. Le programme
ne change jamais le statut. Les annotations restent indépendantes des chunks.

Seules les 20 questions sont encodées une fois par modèle : 60 vecteurs de
requêtes pour MiniLM, E5 et BGE-M3. Aucun document ou chunk n’est réencodé ;
aucun index n’est reconstruit. Aucune installation, aucun téléchargement,
générateur de réponses ou LLM n’intervient dans cette évaluation.

## Pertinence et formules

Pour un chunk c et une référence r du **même document**, avec positions Unicode
Python et fin exclusive :

```text
intersection(c,r) = max(0, min(c.end_char,r.end_char) - max(c.start_char,r.start_char))
couverture(c,r) = intersection(c,r) / (r.end_char-r.start_char)
correspondance(c,r) si 2 * intersection(c,r) >= r.end_char-r.start_char
```

Le seuil de 50 % est inclusif, rapporté à la référence, sans fusion de chunks
individuellement sous le seuil. Des textes semblables d’un autre document ne
correspondent pas. Les IDs des chunks servent seulement à la traçabilité et à
la correspondance avec les index, jamais de Ground Truth.

Pour les cinq résultats ordonnés d’une question q :

- **Precision@5** = nombre de chunks couvrant au moins une référence / 5.
- **Recall@5** = nombre de `reference_id` distincts couverts par ces chunks /
  nombre total de références de q.
- **Reciprocal Rank** = 1 / rang du premier chunk pertinent ; 0 si aucun.
- **MRR** = moyenne des Reciprocal Ranks sur les 20 questions, échecs inclus.

Un chunk couvrant plusieurs références compte une fois en Precision et peut
couvrir plusieurs unités au Recall. Plusieurs chunks couvrant la même référence
comptent chacun en Precision, mais cette référence ne compte qu’une fois au
Recall. La Precision ne pénalise donc pas directement la redondance des preuves.

Les moyennes de Precision et Recall sont **macro par question**, avec le même
poids pour chacune, malgré leurs nombres de références différents. Les moyennes
par catégorie utilisent cinq questions par configuration. Les moyennes par
groupe de configurations sont descriptives, sans test de significativité.

## Ordre et réutilisation des calculs

`configs/evaluation.json` conserve K=5, quatre threads CPU et le seuil figé.
Le chargement des modèles est séquentiel, hors ligne, dans trois processus
distincts. Chaque processus libère sa mémoire et isole le réglage des threads
interop PyTorch. Le chargeur existant impose CPU, float32, normalisation L2,
batch_size=16 et `local_files_only=True`. Un seul appel `encode` traite les
20 questions d’un modèle (avec ses lots internes), après application de
`query: ` pour E5 ; aucun préfixe supplémentaire pour les deux autres modèles.

Les snapshots locaux, révisions, dimensions, versions et paramètres doivent
correspondre exactement aux runtimes des embeddings du corpus. Les mêmes
vecteurs de requêtes sauvegardés sont ensuite réutilisés pour les 13 index du
modèle. L’exécution suit E01–E12 (principales), puis E13–E39 (complémentaires),
avec les questions Q01–Q20 dans le même ordre : **39 × 20 = 780 recherches**.

Les helpers existants vérifient les embeddings sauvegardés, leurs normes et
dimensions, les IDs ordonnés, les métadonnées, les signatures et les vecteurs
reconstruits des index IndexFlatIP. Pour chaque Top-5, le contrôle vérifie aussi
les positions, les scores par produit scalaire des vecteurs sauvegardés et
les références couvertes. Ces produits scalaires de contrôle sont hors mesure
de recherche et ne constituent pas de nouvelles recherches FAISS.

## Mesure des temps

Le chronomètre monotone `perf_counter` du module d’embeddings mesure séparément
le chargement du modèle, la tokenisation diagnostique (troncature) et l’appel
`encode` des 20 questions. Le temps d’encodage comprend le prétraitement interne
normal du modèle et ses lots ; il exclut le chargement, la tokenisation
diagnostique supplémentaire, la validation et les écritures. La résolution du
snapshot et le hachage des fichiers, réalisés avant le chronomètre de chargement
existant, ne sont pas inclus dans ce temps. Ce n’est pas un temps total utilisateur.

Pour la recherche, un vecteur contigu float32 est préparé avant le chronomètre.
`perf_counter_ns` entoure seulement `index.search(query, 5)`, y compris le coût
du passage Python/FAISS et de l’allocation des sorties. Chargement des index,
contrôles, appariement aux références, calcul des métriques et écritures sont
exclus. La moyenne d’une configuration est la somme des 20 durées / 20.
Les temps d’encodage et de recherche ne sont pas additionnés comme si chaque
configuration réencodait ses requêtes.

Une seule recherche est mesurée par question/index ; aucun échauffement ou
répétition n’ajoute de recherches aux 780 requêtes. Les premières recherches
peuvent subir un état différent des caches. Ordre fixe, charge système,
ordonnancement CPU, résolution du chronomètre et caches peuvent influencer les
durées : elles décrivent cette exécution, sans estimation robuste de latence
ni attribution causale aux modèles. L’encodage en lot n’est pas une latence
d’encodage interactive par question. Les durées initiales sont conservées à la
reprise ; elles ne deviennent pas des temps de lecture du cache.

## Reprise, intégrité et sorties

Le cache local ignoré par Git est `data/processed/evaluation/` : requêtes `.npy`,
IDs, métadonnées, temps et un checkpoint JSON atomique par expérience. Les
signatures lient les questions, le corpus, les runtimes, les fichiers de
configuration, le code, les versions logicielles, les index et les requêtes.
Les fichiers sont hachés, et les métriques sont recalculées depuis les traces
et les positions pour les vérifier, sans nouvelle recherche ou nouvel encodage.

Un artefact incompatible, incomplet ou corrompu bloque la reprise plutôt que
d’être silencieusement réutilisé ou écrasé. Une interruption pendant une
configuration peut nécessiter de reprendre ses 20 recherches si son checkpoint
final n’a pas été écrit ; les expériences terminées sont conservées. Une
interruption pendant la sauvegarde des requêtes peut laisser un cache incomplet,
qui est signalé explicitement. Ne pas supprimer les preuves figées pour le
contourner ; diagnostiquer le fichier manquant avant toute relance.

| Fichier | Contenu |
| --- | --- |
| `results/metrics/evaluation_results.csv` | 780 lignes, métriques et temps par question/configuration |
| `results/metrics/evaluation_summary.csv` | 39 lignes, moyennes macro et temps de recherche |
| `results/metrics/retrieval_timings.csv` | 3 lignes d’encodage des requêtes + 39 lignes de recherche |
| `results/evaluation_top5.json` | 780 Top-5 : IDs, rangs, scores, positions, références couvertes ; pas de copie des textes |
| `results/evaluation_provenance.json` | Signatures, empreintes, runtimes des requêtes et checkpoints |

Le notebook `06_evaluation.ipynb` lit seulement ces sorties, les chunks et les
annotations sauvegardés. Il ne charge ni modèle ni index et n’exécute pas de
recherche. Il présente les formules, un exemple complet, les 12 configurations
principales, les statistiques des 27 complémentaires, les catégories et les
limites. Les résultats antérieurs et le Ground Truth restent inchangés.

## Limites de l’interprétation

Le seuil de couverture est une approximation géométrique de la pertinence :
couvrir la moitié des caractères ne garantit pas d’inclure le fait décisif.
Des références longues peuvent désavantager les petits chunks ; des références
très courtes peuvent être couvertes sans contexte. Leur subdivision change
le dénominateur du Recall et le poids implicite des faits. Un passage pertinent
non annoté ou une reformulation ailleurs peut être considéré non pertinent.
Un grand chunk peut couvrir plusieurs preuves, même s’il contient beaucoup de
texte secondaire. L’absence de fusion de chunks sous le seuil est conventionnelle.

Les 20 questions et leurs catégories forment un petit échantillon français,
sans jeu de test indépendant ni exhaustivité garantie. Des questions partagent
des preuves ; leurs observations sont dépendantes. Les 39 configurations sont
évaluées sur les mêmes questions : classer leurs scores ne prouve pas une
supériorité généralisable. Les 27 configurations complémentaires décrivent la
sensibilité aux paramètres ; leur exploration ne doit pas être présentée comme
une sélection validée sur un jeu indépendant. Les troncatures et limites de
contexte propres aux modèles, documentées à l’exercice 3, restent applicables.
Ces métriques évaluent le retrieval, pas la qualité d’une réponse générée.

## Commandes PowerShell (racine du dépôt)

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_evaluation.py -v
.\.venv\Scripts\python.exe -u -m src.evaluation run
.\.venv\Scripts\python.exe -m src.evaluation validate
.\.venv\Scripts\python.exe scripts/run_evaluation_notebook.py
```

`run` réutilise les requêtes et expériences compatibles déjà sauvegardées.
`validate` exige toutes les sorties et ne charge aucun modèle, n’encode rien
et n’appelle pas `index.search`. Il lit les index et embeddings pour vérifier
leur correspondance exacte aux traces. Aucun push ou merge n’est nécessaire.

## Exécution du notebook et contrôles réalisés

Les sept cellules de code ont été exécutées séquentiellement par Python avec
capture de stdout et des rendus Markdown IPython. Le script reproductible est
`scripts/run_evaluation_notebook.py` ; il n’exécute que le notebook de confiance
du projet et sauvegarde ses sorties réelles. Il n’installe rien et n’utilise pas
nbclient ou nbformat. Le lancement du noyau Jupyter a rencontré
`PermissionError: [WinError 5] Access is denied` lors de la protection Windows
du fichier de connexion ; aucune permission ou protection n’a été contournée.
L’exécution séquentielle ne crée pas de fichier de connexion et ne change pas
le système. Le notebook reste ouvrable normalement dans VS Code/Jupyter.

Les 12 tests d’évaluation et les 14 tests du protocole ont réussi. La validation
réelle a confirmé les 780 recherches, les 39 agrégats et 3 900 résultats classés,
avec toutes les métriques dans [0,1]. Une reprise a été vérifiée en interdisant
explicitement les processus d’encodage, le chargement de modèle et
`IndexFlatIP.search` ; ses fichiers sont restés identiques. Les 270 artefacts
antérieurs et le Ground Truth protégés avant l’exécution sont restés inchangés.
Aucune conclusion de supériorité générale ne découle de ces contrôles.
