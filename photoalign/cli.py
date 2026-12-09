from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .align import MODELS, lightglue_available
from .pipeline import Options, align_set, find_pairs


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="photoalign",
        description="Aligne et recadre des photos pour qu'elles se superposent parfaitement "
                    "(effet avant/après, time-lapse). La première image sert de référence.",
    )
    p.add_argument("images", nargs="*", type=Path,
                   help="référence puis image(s) à aligner dessus")
    p.add_argument("--pairs", type=Path, metavar="DOSSIER",
                   help="traite toutes les paires nom_avant/nom_apres (ou before/after) d'un dossier")
    p.add_argument("-o", "--out", type=Path, default=Path("aligned"), help="dossier de sortie (défaut : ./aligned)")
    p.add_argument("--model", choices=("auto", *MODELS), default="auto",
                   help="transformation : auto (homographie si fiable), homography, affine, similarity, translation")
    p.add_argument("--matcher", choices=("auto", "sift", "lightglue"), default="auto",
                   help="auto = LightGlue si installé, sinon SIFT")
    p.add_argument("--ecc", action="store_true",
                   help="raffinement dense ECC (utile sur scènes peu texturées et peu modifiées)")
    p.add_argument("--manual", action="store_true",
                   help="calage à la main : tu cliques 4+ points communs, l'outil affine autour")
    p.add_argument("--points", type=Path, metavar="JSON",
                   help="réutilise des points de calage enregistrés par --manual")
    p.add_argument("--no-crop", action="store_true", help="garde le cadre de la référence (bords noirs possibles)")
    p.add_argument("--aspect", default="free",
                   help="ratio du recadrage : free (max de surface), original, 16:9, 4:3, 1:1…")
    p.add_argument("--margin", type=int, default=0, help="px rognés en plus sur chaque bord")
    p.add_argument("--max-side", type=int, default=2000,
                   help="taille de travail pour la détection (défaut 2000 px)")
    p.add_argument("--overlay", action="store_true", help="exporte aussi un fondu 50/50 pour vérifier")
    p.add_argument("--quality", type=int, default=95, help="qualité JPEG/WebP (défaut 95)")
    p.add_argument("--suffix", default="_aligned", help="suffixe des fichiers de sortie")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    opt = Options(model=args.model, matcher=args.matcher, ecc=args.ecc,
                  crop=not args.no_crop, aspect=args.aspect, margin=args.margin,
                  max_side=args.max_side, overlay=args.overlay, quality=args.quality,
                  suffix=args.suffix, manual=args.manual, points=args.points)

    if args.matcher == "lightglue" and not lightglue_available():
        print("LightGlue demande torch + kornia :  pip install 'photoalign[lightglue]'", file=sys.stderr)
        return 2

    jobs: list[list[Path]] = []
    if args.pairs:
        pairs = find_pairs(args.pairs)
        if not pairs:
            print(f"Aucune paire *_avant/*_apres trouvée dans {args.pairs}", file=sys.stderr)
            return 1
        jobs += [[b, a] for b, a in pairs]
    if args.images:
        if len(args.images) < 2:
            print("Il faut au moins deux images (référence + une autre).", file=sys.stderr)
            return 2
        jobs.append(list(args.images))
    if not jobs:
        build_parser().print_help()
        return 2

    failures = 0
    for paths in jobs:
        missing = [p for p in paths if not p.exists()]
        if missing:
            print(f"Introuvable : {', '.join(map(str, missing))}", file=sys.stderr)
            failures += 1
            continue
        print(f"Référence : {paths[0].name}")
        try:
            outs = align_set(paths, args.out, opt)
            print(f"  -> {', '.join(str(o) for o in outs)}")
        except Exception as e:
            print(f"  ÉCHEC : {e}", file=sys.stderr)
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
