# CPU et GPU face à un million de commandes

Calcul du chiffre d’affaires et de la marge brute par mois, canal et catégorie sur un million de commandes fictives en francs suisses. Le programme compare pandas sur CPU et cuDF sur GPU NVIDIA. Une troisième implémentation avec NumPy vérifie chaque groupe au centime près.

## Exécuter

Avec Python 3.11 ou plus récent et les dépendances de `requirements.txt`, exécuter `python benchmark.py --cpu-only` pour le contrôle CPU. Sur une machine NVIDIA avec cuDF et CuPy compatibles, exécuter `python benchmark.py` pour les deux moteurs. Chaque scénario comprend deux passages de chauffe et quinze mesures, en alternant l’ordre des moteurs.

La commande produit du JSON avec les mesures brutes, les médianes, les versions, les sommes de contrôle et l’empreinte des 360 groupes.
