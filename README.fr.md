<p align="center">
  <img src="fps_logo.png" alt="Logo FPS" width="400">
</p>

# Fiber Packing System (FPS)

*Langue : **Français** · [English](README.md)*

[![Licence : AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![tests](https://github.com/dev7cd/fps/actions/workflows/tests.yml/badge.svg)](https://github.com/dev7cd/fps/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25051554.svg)](https://doi.org/10.5281/zenodo.25051554)

**FPS** est un paquet Python libre qui génère des **microstructures
triphasées périodiques** (matrice, fibres, pores sphériques) pour
l'homogénéisation numérique, avec la particularité de traiter des **fibres
longues et courbes**. Chaque VER est audité (aucun export si fibres et pores ne
sont pas disjoints, images périodiques comprises), reproductible à partir d'une
graine et décrit par un enregistrement paramétrique compact à partir duquel les
exports CAO, éléments finis et voxel peuvent être régénérés.

Ce README est une présentation en français. La référence complète (tous les
paramètres, l'export Abaqus, le contrôle des exports, les algorithmes) est le
[README anglais](README.md).

## Points clés

- **Fibres courbes lisses** : lignes moyennes en splines de Catmull–Rom portant
  un **repère de Bishop** (sans torsion) ; sections circulaires (un profil
  super-elliptique existe dans `geometry/sections.py`, mais il n'est encore ni
  audité ni voxelisé : `main.py` le refuse).
- **Empilement dense admissible** : une **marche auto-évitante constructive
  (CSAW)** suivie d'une densification par **réarrangement collectif** dépasse la
  limite de blocage du placement séquentiel, sans modifier le rayon des fibres
  (temps et fractions volumiques mesurés : [README anglais, *Performance*](README.md#performance)).
- **Sorties certifiées** : un **audit géométrique bloquant**, avec son propre
  noyau de distance, refuse tout export si deux fibres (ou une fibre et ses
  images périodiques) s'intersectent, ou si un pore chevauche une fibre ou un
  autre pore.
- **Microstructures triphasées** : pores sphériques optionnels qui ne
  chevauchent ni les fibres (images périodiques comprises) ni les autres pores.
- **Reproductible par construction** : une graine (tirée et enregistrée si elle
  n'est pas donnée) reproduit un VER bit à bit, et `regenerate.py` refait tous
  les exports à partir de l'enregistrement paramétrique, sans relancer le placement.
- **Exports** : JSON paramétrique, CAO (STEP), maillage éléments finis conforme
  (Gmsh, périodique en option), champ voxel pour FFT, Nastran `.bdf`, maillage
  voxel Abaqus `.inp` avec équations de périodicité.

## Chaîne de traitement

```
Étape 1 : placement constructif (CSAW)            -> generation/generator.py
Étape 2 : densification (réarrangement collectif) -> generation/optimizer_dynamic.py
Étape 3 : audit géométrique bloquant des fibres   -> validation/geometric_audit.py
Étape 4 : porosité (option) + audit des pores     -> generation/porosity_gen.py, validation/geometric_audit.py
Étape 5 : statistiques et exports                 -> main.py
```

## Installation

Python ≥ 3.9 (suite de tests exécutée sous Python 3.9, 3.11, 3.12 et 3.13 sous
Linux, et 3.12 sous macOS et Windows, avec NumPy 1.x ou 2.x).

```bash
git clone https://github.com/dev7cd/fps.git
cd fps
pip install -r requirements.txt        # ou : pip install -e ".[gui,dev]"
```

L'installation en paquet fournit trois commandes : `fps` (= `python main.py`),
`fps-regenerate` (= `python regenerate.py`) et `fps-gui` (= `python gui.py`).
Numba compile ses noyaux au premier lancement et les met en cache sur disque.
Tests : `pytest`.

## Utilisation

```bash
# VER minimal
python main.py --dims 1 1 1 --vf 0.05 --radius 0.02 --seed 42

# VER orienté, poreux, avec tous les exports
python main.py --dims 1 1 1 --vf 0.30 --radius 0.02 --seed 7 \
    --bias_type uniaxial --bias_vec1 1 0 0 --strength 0.3 --curvature 60 \
    --porosity --void_vf 0.02 --void_mean 0.03 --void_std 0.006 \
    --res_fft 256 --abaqus --res_abaqus 64 --periodic_mesh --nastran --output RVE_UD_30
```

Avec la trajectoire par défaut (29 à 30 points de contrôle, pas de 0,053), les
fibres mesurent environ 1,55 (longueur d'arc), soit *L/D* ≈ 39 pour `--radius 0.02` ; le rapport
d'aspect se règle avec `--min_pts`, `--max_pts`, `--step` et `--radius`.
`python main.py --help` liste tous les paramètres et leurs valeurs par défaut.

## Fichiers de sortie

| Fichier | Contenu |
|---------|---------|
| `{prefix}_validity.json` | statut des audits géométriques (`passed`, `failed`, `undetermined`), écrit à chaque tentative |
| `{prefix}_parametric.json` | arguments CLI complets, versions logicielles, durées des phases, statistiques, points de contrôle et rayons des fibres, pores, bloc `validity` |
| `{prefix}_roots.csv`, `{prefix}_full_periodic.csv` | points de contrôle des fibres racines / avec images périodiques |
| `{prefix}_voxelmap.npy`, `{prefix}_slice****.pgm` | grille voxel uint8 (matrice 0, fibre 128, pore 255) et coupes PGM |
| `{prefix}.step`, `{prefix}.msh` | CAO et maillage Gmsh (sauf `--no_mesh`) ; groupes physiques `MATRIX`, `INCLUSIONS` (fibres) et `PORES` |
| `{prefix}.bdf`, `{prefix}.inp` | Nastran (`--nastran`), Abaqus voxel (`--abaqus`) |
| `{prefix}_export_check.json` | contrôle des exports CAO et maillage |

## Reproductibilité

- Tous les tirages aléatoires (placement, densification, pores) viennent de
  générateurs initialisés par `--seed` ; sans `--seed`, une graine est tirée,
  affichée et enregistrée. Même commande, même graine et même version de FPS :
  même VER, bit à bit, sur une même plateforme (`tests/test_reproducibility.py`).
  Les arrondis flottants varient légèrement d'un processeur à l'autre ; pour
  partager un VER entre machines, on partage donc son enregistrement.
- `regenerate.py` reconstruit la configuration, les fibres et les pores depuis
  le JSON paramétrique, vérifie que l'enregistrement a le SHA-256 de la
  géométrie auditée et que les fibres reconstruites ont exactement ses points de
  contrôle et ses rayons, relance les deux audits bloquants et réécrit tous les
  exports. Les volumes des fibres, recalculés à partir des splines, peuvent
  différer dans leurs derniers bits sur un autre processeur : ils sont comparés
  avec une tolérance relative de 1e-9, si bien qu'un enregistrement écrit sous
  Linux se régénère sous macOS ou Windows (`tests/test_examples.py`). Seules les
  options d'export peuvent changer :

  ```bash
  python regenerate.py RVE_UD_30_parametric.json --res_fft 512 --no_mesh --output RVE_UD_30_512
  ```

## Cibles non atteintes

Quand une cible ne peut pas être atteinte, FPS n'échoue pas : il exporte le VER
admissible obtenu, affiche un avertissement et écrit dans l'enregistrement
paramétrique, sous `targets`, les valeurs demandées et atteintes avec un indicateur
`met`.

- **Fibres.** Le placement séquentiel s'arrête après `--max_attempts` échecs
  consécutifs. La densification s'arrête ensuite à la cible, quand une passe
  n'arrive plus à insérer une seule fibre de plus (empilement saturé), ou après
  `--opt_iters` passes. Augmenter `--opt_iters` n'aide que dans ce dernier cas ;
  sinon il faut changer la forme des fibres (plus courtes ou plus droites, cellule
  plus grande devant leur longueur, `--min_bend_ratio` ou `--clearance` plus petits).
- **Pores.** Les pores sont insérés un par un et jamais déplacés. Après 50 rejets
  consécutifs, le rayon est tiré avec une moyenne qui décroît progressivement
  jusqu'à 0,3 × `--void_mean`, et l'insertion s'arrête après 30 000 tentatives. Dans
  un empilement dense, les pores sont donc plus petits que demandé : avec 30 % de
  fibres, leur rayon moyen est inférieur de 8 à 21 % à `--void_mean` pour 1 à 5 % de
  pores, et 5 % n'est pas atteint (3,8 à 4,2 % sur trois graines).

Dans tous les cas, les deux audits bloquants portent sur ce qui est exporté : une
cible non atteinte ne produit jamais un VER invalide. Détails dans le
[README anglais](README.md#targets-not-reached).

## Tests

`pytest` exécute 324 tests, lancés par GitHub Actions à chaque pull request et à
chaque push sur `main` (Linux avec Python 3.9, 3.11, 3.12 et 3.13 ; macOS et
Windows avec Python 3.12).

| Domaine | Ce qui est vérifié | Tests |
|---------|--------------------|------:|
| Géométrie des lignes moyennes | borne spline-échantillons valable en tout point d'une évaluation dense, borne de courbure, longueurs d'arc, arcs de Bézier de la CAO identiques à la spline, repères de Bishop, rayon de courbure et absence d'auto-contact maintenus par la génération et la densification | 76 |
| Détection de collision pendant la génération | distances segment-segment et polyligne-polyligne dans des configurations connues, image minimale, jeu ; table de hachage spatiale | 48 |
| Génération | valeurs par défaut, repliement dans la cellule et images fantômes, fin du retour arrière de la CSAW, fenêtre de cellule, densification, pores | 66 |
| Audit final | noyau de distance contre un oracle rationnel exact, images périodiques contre un balayage exhaustif des décalages dans [-3, 3]³, verdict `undetermined` motivé pour toute entrée indécidable, code de sortie 1 sans export en cas d'échec, plis et auto-contact à verdict connu, empreintes SHA-256 recalculées, cas pore-pore, pore-fibre et pore-face | 85 |
| Descripteurs | distances au plus proche voisin, K de Ripley, g(r), Voronoï sur des grilles régulières et des processus de Poisson | 12 |
| Exports | STEP sans géométrie libre, pores dans leur propre groupe `PORES`, contrôle des exports avec temps et qualité des éléments, export Abaqus (un C3D8 par voxel, ensembles, équations de périodicité), refus des sections non circulaires par le voxeliseur | 24 |
| Reproductibilité | même graine, même VER bit à bit ; `regenerate.py` refait tous les exports ; les enregistrements des deux VER de l'article reconstruisent leur géométrie auditée, y compris sous macOS (arm64) | 13 |

Le détail par fichier est dans le [README anglais](README.md#tests).

## Performance

Mesuré avec FPS v7.1.0 sur un portable (Intel Core i5-1335U), un fil d'exécution par
VER, cellule unité, `--radius 0.02`, trajectoire par défaut (*L/D* ≈ 39) : 26 fibres
à V_f = 5 % en ≈ 4 s, 103 fibres à 20 % en ≈ 3 min, 155 fibres à 30 % en ≈ 13 min.
Le placement séquentiel seul cale vers V_f ≈ 17 %. Le voxeliseur prend 0,42 s pour
une grille 256³ et 1,9 s pour 512³. Scripts et résultats bruts : `benchmarks/`
(détail dans le [README anglais](README.md#performance)).

## Interface graphique

`python gui.py` (ou `fps-gui`) : panneau de paramètres, vue 3D, console en temps
réel, barre de progression ; la génération tourne dans un sous-processus.

## Documentation

- Référence de l'API (Doxygen) : `docs/html/index.html` (régénérer avec `doxygen Doxyfile`)
- Benchmarks et scripts des figures de l'article : `benchmarks/`

## Auteur

**Devine Ngouloubi**, développeur (concept, conception et implémentation).
Laboratoire de Mathématiques Nicolas Oresme (LMNO, UMR 6139), Université de
Normandie, UNICAEN, CNRS, Caen, France.

## Citation

Merci de citer le logiciel avec sa version (voir [CITATION.cff](CITATION.cff)).
Chaque version est archivée sur Zenodo : https://doi.org/10.5281/zenodo.25051554
désigne toutes les versions, et chaque version a son propre DOI
(10.5281/zenodo.25051553 pour la 7.1.0). Les enregistrements des VER des benchmarks
sont archivés à l'adresse https://doi.org/10.5281/zenodo.25052917.
L'algorithme de placement constructif (CSAW) de l'étape 1 a été décrit pour la
première fois dans :

```bibtex
@article{Ngouloubi2026CSAW,
  title   = {A geometric algorithm for dense 3D RVEs of long curved fiber composites},
  author  = {Ngouloubi, Devine and Cho{\"\i}, Daniel and Karamian-Surville, Philippe},
  journal = {Composite Structures},
  volume  = {391},
  pages   = {120524},
  year    = {2026},
  doi     = {10.1016/j.compstruct.2026.120524}
}
```

## Licence

FPS est distribué sous **GNU Affero General Public License v3.0 ou ultérieure
(AGPL-3.0-or-later)**, voir [LICENSE](LICENSE) (texte identique dans
[Licence.txt](Licence.txt)). Vous êtes libre d'utiliser, d'étudier, de modifier
et de partager le logiciel ; si vous distribuez une version modifiée **ou
l'exploitez comme service réseau**, vous devez en publier le code source sous la
même licence. Les dépendances gardent leurs propres licences, voir [NOTICE](NOTICE).
