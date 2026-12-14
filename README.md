# Un million de commandes sur CPU et GPU

Sur la même machine Google Colab, lire un fichier Parquet et calculer le chiffre d’affaires et la marge brute a pris **134,04 ms avec pandas sur CPU** et **27,87 ms avec cuDF sur GPU**. Le gain médian est de **106 ms** par rapport. Pour un rapport quotidien, le CPU termine déjà en moins de deux dixièmes de seconde.

![Durées médianes en millisecondes. Fichier Parquet compris, 134,04 sur CPU et 27,87 sur GPU. En mémoire, 114,21 sur CPU et 17,22 sur GPU.](results/temps.png)

[Les 60 mesures et les versions](results/colab-l4.json) · [Code exécuté sur Colab](https://github.com/7Alex4/sales-cpu-gpu/tree/8640f63b87529bfc895bcfac6cc78d959d4e1b13) · [Parcours Google Cloud et NVIDIA](https://developers.google.com/learn/pathways/speed-up-data-analytics-GPUs)

## Que calcule le rapport ?

Chaque ligne représente une commande fictive. Le programme écarte les annulations, multiplie les prix et les coûts par les quantités, puis additionne le nombre de commandes, le chiffre d’affaires et la marge brute pour 12 mois, 3 canaux et 10 catégories. Tous les montants sont calculés en centimes entiers.

| Contrôle | Résultat |
| --- | ---: |
| Commandes retenues | 929 888 sur 1 000 000 |
| Chiffre d’affaires | 704 242 571,17 CHF |
| Marge brute | 193 738 531,36 CHF |
| Groupes identiques au calcul indépendant | 360 sur 360 |

[Le générateur](sales.py) utilise NumPy PCG64 avec la graine 42. Un second calcul additionne les commandes par index avec NumPy, indépendamment du groupement pandas ou cuDF. Après chaque passage, les trois indicateurs de chaque groupe doivent correspondre exactement. Le programme s’arrête dès le premier écart.

## Ce que le chronomètre inclut

Le 14 décembre 2026, la machine Colab exposait un Intel Xeon à 2,20 GHz, 12 processeurs logiques et un NVIDIA L4. Le test compare deux combinaisons de matériel et de bibliothèque, pandas 2.2.3 et cuDF 26.06.00. Le résultat dépend de cette configuration et du travail demandé.

- **Depuis le fichier, facteur 4,81.** Chaque passage relit le même fichier Parquet Snappy local de 6 177 236 octets. Lecture, décompression, calcul et retour du résultat en mémoire CPU sont chronométrés. Le cache du système reste actif.
- **En mémoire, facteur 6,63.** Les lignes sont déjà en RAM pour pandas ou en mémoire GPU pour cuDF. Le transfert initial vers le GPU est exclu. Le retour des 360 groupes en mémoire CPU reste inclus.

[Le banc d’essai](benchmark.py) alterne l’ordre des moteurs. Pour chaque combinaison, deux passages de chauffe précèdent quinze mesures. Les ratios divisent les médianes non arrondies. La synchronisation CUDA encadre le calcul GPU. La génération, les imports, le démarrage de Colab, le contrôle et le tri de vérification sont hors chronomètre.

## Reproduire les mesures

Sur une machine NVIDIA avec Python 3.11 ou plus récent, [cuDF et CuPy compatibles avec CUDA](https://docs.rapids.ai/install/), utiliser un processus Python neuf. Sur Colab, choisir un environnement GPU et lancer ces commandes dans une cellule.

```python
!git clone https://github.com/7Alex4/sales-cpu-gpu.git
!cd sales-cpu-gpu && git checkout 8640f63b87529bfc895bcfac6cc78d959d4e1b13 && python benchmark.py
```

Pour refaire le contrôle sur CPU uniquement, depuis le dépôt avec un environnement Python isolé actif, exécuter les commandes suivantes.

```sh
python -m pip install -r requirements.txt pytest
python -m pytest -q
python benchmark.py --cpu-only
```

Comparer les champs `sha256` et `totals` à ceux du [résultat de référence](results/colab-l4.json). L’empreinte porte sur les 360 lignes agrégées triées par mois, canal et catégorie, encodées en entiers signés 64 bits de poids faible en premier.

## Exercice d’origine

Le [notebook de Google Cloud et NVIDIA](https://github.com/GoogleCloudPlatform/ai-ml-recipes/blob/dba4d2e4cb5b9591c63e247990ec9da8ec95a8e2/notebooks/analytics/gpu_accelerated_analytics.ipynb) a servi de point de départ. Il utilise l’accélérateur `cudf.pandas` sur des données de taxis. Le projet de ventes utilise cuDF directement pour vérifier que le traitement produit bien une table GPU. Les mesures ci-dessus concernent uniquement les commandes fictives.
