# photoalign

Aligne et recadre automatiquement des photos pour qu'elles se superposent au pixel près : effet avant/après, slider de comparaison, time-lapse de chantier, suivi de progression.

La première image sert de référence. Les suivantes sont déformées pour coller dessus, puis toutes sont recadrées sur **la même zone commune**. Les fichiers de sortie ont donc exactement la même taille et le même cadrage.

## Installation

```bash
git clone https://github.com/cubikean/photoalign.git
cd photoalign
pip install .                 # SIFT, léger (OpenCV + Pillow)
pip install ".[lightglue]"    # + DISK/LightGlue (torch), plus robuste
pip install ".[heic]"         # + photos iPhone .heic
pip install ".[manual]"       # + calage à la main (--manual)
pip install ".[all]"          # tout ce qui précède
```

## Utilisation

```bash
# une paire
photoalign avant.jpg apres.jpg

# plusieurs images alignées sur la première (time-lapse)
photoalign j0.jpg j7.jpg j14.jpg j30.jpg -o sortie/

# tout un dossier : cuisine_avant.jpg + cuisine_apres.jpg, salon_before.png + salon_after.png…
photoalign --pairs photos/ -o sortie/

# recadrage au ratio d'origine + fondu 50/50 pour vérifier
photoalign avant.jpg apres.jpg --aspect original --overlay

# photos trop différentes pour le calage auto (rénovation lourde, autre saison) :
# tu cliques 4+ détails communs, l'outil affine automatiquement autour
photoalign avant.jpg apres.jpg --manual --overlay
```

Pour chaque image, la console indique la correction appliquée (zoom, rotation, décalage, perspective) et le nombre de points fiables. Si le calage automatique n'est pas sûr, l'outil s'arrête avec un message clair au lieu de sortir une image non alignée.

## Calage manuel

`--manual` ouvre une fenêtre avec l'avant à gauche et l'après à droite.

- Clique un détail à gauche (coin de fenêtre, angle de toit, gouttière…), puis le même détail à droite. Recommence pour au moins 4 paires, bien réparties dans l'image.
- Clic droit pour annuler le dernier point, Entrée pour valider.

L'outil cherche ensuite automatiquement les correspondances cohérentes avec ton calage pour l'affiner au sous-pixel. Les points sont enregistrés dans `sortie/<nom>_points.json`, réutilisables avec `--points` pour relancer sans recliquer.

Sans installation : `python -m photoalign avant.jpg apres.jpg`.

| Option | Effet |
|---|---|
| `-o DOSSIER` | dossier de sortie (défaut `./aligned`) |
| `--aspect` | `free` (surface max, défaut), `original`, `16:9`, `4:3`, `1:1`… |
| `--model` | `auto` (défaut), `homography`, `affine`, `similarity`, `translation` |
| `--matcher` | `auto` (LightGlue si installé, sinon SIFT), `sift`, `lightglue` |
| `--manual` | calage à la main (4+ points cliqués), puis affinage automatique |
| `--points F.json` | réutilise des points enregistrés par `--manual` |
| `--ecc` | raffinement dense sous-pixel (scènes peu texturées et peu modifiées) |
| `--margin N` | rogne N px de plus sur chaque bord |
| `--no-crop` | garde le cadre de la référence (bords noirs possibles) |
| `--overlay` | exporte `*_overlay.jpg` (fondu 50/50) pour contrôler |

## Comment ça marche

1. **Points d'intérêt et appariement**
   - **SIFT** (RootSIFT, égalisation CLAHE, test de ratio de Lowe + vérification croisée).
   - Ou **DISK + LightGlue** (réseau de neurones, via kornia), nettement plus fiable quand la lumière, la saison ou une bonne partie de la scène ont changé.
   Les correspondances de plusieurs sources (LightGlue, SIFT à deux échelles) sont cumulées quand les points manquent.
2. **Estimation robuste MAGSAC++** (`cv2.USAC_MAGSAC`, repli RANSAC sous OpenCV 4) d'une homographie, ou d'une similitude (zoom + rotation + décalage) s'il y a trop peu de points pour la perspective. Les transformations dégénérées et les calages dus au hasard (trop peu de points cohérents) sont rejetés.
3. **ECC (optionnel)** : raffinement dense pyramidal. Il n'est gardé que s'il reste cohérent avec les points, parce qu'une photo « après » contient par nature des zones modifiées qui peuvent le tromper.
4. **Déformation** de l'image en Lanczos, puis calcul du **plus grand rectangle** entièrement couvert par toutes les images (algorithme de l'histogramme, avec contrainte de ratio possible).

Chaque image affiche dans la console le modèle retenu, le nombre de points fiables et l'erreur de reprojection en pixels. Avec moins d'une vingtaine de points fiables ou plus de 2 px d'erreur, vérifie le résultat avec `--overlay`.

## Limites

Une homographie est exacte pour une scène plane (façade, mur, tableau) ou si l'appareil a seulement tourné sur place. Si tu t'es déplacé dans une scène profonde (une pièce, un jardin), le premier plan et l'arrière-plan ne peuvent pas coller tous les deux en même temps : c'est la parallaxe. L'outil cale alors le plan qui a le plus de détails.

Le recalage reste volontairement global, sans déformation locale : un flux optique « réparerait » la parallaxe mais déformerait aussi les changements que tu veux justement montrer.

Pour limiter la parallaxe à la prise de vue : trépied ou repères au sol, même focale, et une appli de caméra « fantôme » qui superpose la photo précédente.

## Tests

```bash
pip install ".[dev]" && pytest
```

Licence MIT.
