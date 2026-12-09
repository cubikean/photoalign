"""Chargement, alignement de N images sur une référence, recadrage, export."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .align import AlignResult, estimate_transform
from .crop import largest_valid_rect

try:  # support HEIC/HEIF (photos iPhone) si pillow-heif est installé
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass


IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp", ".heic", ".heif"}


def load_image(path: Path) -> np.ndarray:
    """Charge en BGR en appliquant l'orientation EXIF (photos de téléphone)."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def save_image(path: Path, img: np.ndarray, quality: int = 95) -> None:
    ext = path.suffix.lower()
    if ext in (".heic", ".heif"):
        path = path.with_suffix(".jpg")
        ext = ".jpg"
    params = []
    if ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    elif ext == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, quality]
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError(f"Impossible d'écrire {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))  # gère les chemins non-ASCII sous Windows


def parse_aspect(value: str | None, ref_shape) -> float | None:
    if value in (None, "free", "libre"):
        return None
    if value in ("original", "orig"):
        h, w = ref_shape[:2]
        return w / h
    m = re.fullmatch(r"(\d+(?:\.\d+)?)[:/x](\d+(?:\.\d+)?)", value)
    if not m:
        raise ValueError(f"Ratio invalide : {value} (ex. 16:9, 4:3, 1:1, original, free)")
    return float(m.group(1)) / float(m.group(2))


def describe(H: np.ndarray, shape) -> str:
    """Résumé lisible de la correction appliquée à l'image."""
    h, w = shape[:2]
    c = cv2.perspectiveTransform(np.float32([[[w / 2, h / 2]]]), H)[0, 0]
    A = H[:2, :2] / H[2, 2]
    scale = float(np.sqrt(abs(np.linalg.det(A))))
    rot = float(np.degrees(np.arctan2(A[1, 0] - A[0, 1], A[0, 0] + A[1, 1])))
    persp = float(np.hypot(H[2, 0], H[2, 1]) * max(h, w))
    return (f"correction : zoom ×{scale:.3f}, rotation {rot:+.2f}°, décalage "
            f"({c[0] - w / 2:+.0f}, {c[1] - h / 2:+.0f}) px, perspective {persp:.3f}")


@dataclass
class Options:
    model: str = "auto"
    matcher: str = "auto"
    ecc: bool = False
    crop: bool = True
    aspect: str | None = "free"
    margin: int = 0            # px retirés en plus sur chaque bord après recadrage
    max_side: int = 2000
    overlay: bool = False
    quality: int = 95
    suffix: str = "_aligned"
    manual: bool = False       # calage par points cliqués
    points: Path | None = None  # fichier JSON de points (sans fenêtre)


def align_set(paths: list[Path], out_dir: Path, opt: Options, log=print) -> list[Path]:
    """Aligne paths[1:] sur paths[0] et recadre toutes les images à l'identique."""
    ref = load_image(paths[0])
    h, w = ref.shape[:2]
    warped: list[np.ndarray] = [ref]
    common = np.full((h, w), 255, np.uint8)

    for p in paths[1:]:
        mov = load_image(p)
        if opt.manual or opt.points:
            from .manual import load_points, pick_points, save_points, transform_from_points
            if opt.points:
                pr, pm = load_points(opt.points)
            else:
                pr, pm = pick_points(ref, mov, f"{paths[0].name}  ←  {p.name}")
                out_dir.mkdir(parents=True, exist_ok=True)
                save_points(out_dir / f"{p.stem}_points.json", pr, pm)
            res = transform_from_points(ref, mov, pr, pm, max_side=opt.max_side)
        else:
            res: AlignResult = estimate_transform(ref, mov, model=opt.model, matcher=opt.matcher,
                                                  max_side=opt.max_side, ecc=opt.ecc)
        log(f"  {p.name}: modèle={res.model}, points={res.n_inliers}/{res.n_matches} "
            f"({res.inlier_ratio:.0%}), erreur={res.rms_error:.2f}px"
            f"{', affiné ECC' if res.refined else ''}")
        log(f"    {describe(res.H, mov.shape)}")
        for wmsg in res.warnings:
            log(f"    ! {wmsg}")
        img = cv2.warpPerspective(mov, res.H, (w, h), flags=cv2.INTER_LANCZOS4,
                                  borderMode=cv2.BORDER_CONSTANT)
        valid = cv2.warpPerspective(np.full(mov.shape[:2], 255, np.uint8), res.H, (w, h),
                                    flags=cv2.INTER_NEAREST)
        # on retire 2 px au bord de la zone valide (pixels interpolés avec le noir)
        valid = cv2.erode(valid, np.ones((5, 5), np.uint8))
        common &= valid
        warped.append(img)

    if opt.crop:
        aspect = parse_aspect(opt.aspect, ref.shape)
        x, y, cw, ch = largest_valid_rect(common, aspect)
        if cw < 16 or ch < 16:
            raise RuntimeError("Zone commune trop petite après alignement : les photos se recouvrent à peine.")
        m = opt.margin
        if m and cw > 2 * m and ch > 2 * m:
            x, y, cw, ch = x + m, y + m, cw - 2 * m, ch - 2 * m
        log(f"  recadrage : {cw}x{ch} (garde {cw * ch / (w * h):.0%} de la référence)")
        warped = [im[y:y + ch, x:x + cw] for im in warped]

    outputs = []
    for p, im in zip(paths, warped):
        out = out_dir / f"{p.stem}{opt.suffix}{p.suffix}"
        save_image(out, im, opt.quality)
        outputs.append(out)

    if opt.overlay:
        for p, im in zip(paths[1:], warped[1:]):
            blend = cv2.addWeighted(warped[0], 0.5, im, 0.5, 0)
            save_image(out_dir / f"{p.stem}_overlay.jpg", blend, 90)
    return outputs


PAIR_RE = re.compile(r"^(?P<key>.+?)[ _\-.]*(?P<tag>avant|apres|après|before|after)$", re.I)


def find_pairs(folder: Path) -> list[tuple[Path, Path]]:
    """Repère les paires nom_avant / nom_apres (ou before / after) dans un dossier."""
    groups: dict[str, dict[str, Path]] = {}
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() not in IMG_EXT:
            continue
        m = PAIR_RE.match(f.stem)
        if not m:
            continue
        tag = m.group("tag").lower()
        role = "before" if tag in ("avant", "before") else "after"
        groups.setdefault(m.group("key").lower(), {})[role] = f
    return [(g["before"], g["after"]) for g in groups.values() if "before" in g and "after" in g]
