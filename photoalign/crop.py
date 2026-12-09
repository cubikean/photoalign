"""Recadrage : plus grand rectangle entièrement valide dans la zone commune."""

from __future__ import annotations

import cv2
import numpy as np


def _max_rect(mask: np.ndarray, aspect: float | None) -> tuple[int, int, int, int]:
    """Plus grand rectangle (x, y, w, h) de pixels à 1 dans mask.

    Méthode de l'histogramme (O(H*W)) : pour chaque ligne prise comme bas, on
    énumère les rectangles maximaux. Tout rectangle valide est inclus dans un
    rectangle maximal, donc avec contrainte de ratio il suffit d'inscrire le
    plus grand rectangle de ce ratio dans chacun d'eux.
    """
    H, W = mask.shape
    heights = np.zeros(W + 1, np.int32)  # sentinelle à 0 en fin
    best, best_area = (0, 0, 0, 0), 0
    for y in range(H):
        heights[:W] = np.where(mask[y] > 0, heights[:W] + 1, 0)
        stack: list[tuple[int, int]] = []  # (x de début, hauteur), hauteurs croissantes
        for x in range(W + 1):
            hx = int(heights[x])
            start = x
            while stack and stack[-1][1] >= hx:
                left, h = stack.pop()
                w = x - left
                if h and w:
                    if aspect is None:
                        rw, rh = w, h
                    else:
                        rh = min(h, int(w / aspect))
                        rw = int(rh * aspect)
                    if rw * rh > best_area:
                        best_area = rw * rh
                        best = (left + (w - rw) // 2, y - h + 1 + (h - rh) // 2, rw, rh)
                start = left
            stack.append((start, hx))
    return best


def largest_valid_rect(mask: np.ndarray, aspect: float | None = None,
                       work_side: int = 800) -> tuple[int, int, int, int]:
    """Comme _max_rect mais calculé sur un masque réduit puis ajusté en pleine
    résolution (garanti entièrement à l'intérieur du masque)."""
    h, w = mask.shape
    s = min(1.0, work_side / max(h, w))
    small = mask
    if s < 1.0:
        # INTER_AREA + seuil strict : un pixel réduit n'est valide que si
        # tout son bloc l'est -> le rectangle reste valide une fois agrandi.
        small = cv2.resize((mask > 0).astype(np.float32), (max(1, int(w * s)), max(1, int(h * s))),
                           interpolation=cv2.INTER_AREA) >= 0.999
    x, y, rw, rh = _max_rect(small.astype(np.uint8), aspect)
    if s < 1.0:
        # agrandissement prudent (on rentre d'un pixel réduit de chaque côté)
        x0 = int(np.ceil((x + 1) / s)); y0 = int(np.ceil((y + 1) / s))
        x1 = int(np.floor((x + rw - 1) / s)); y1 = int(np.floor((y + rh - 1) / s))
        x0, y0 = min(x0, w), min(y0, h)
        x1, y1 = max(x1, x0), max(y1, y0)
        x, y, rw, rh = x0, y0, x1 - x0, y1 - y0
        # puis on regagne les pixels perdus tant que le bord reste valide
        x, y, rw, rh = _grow(mask > 0, x, y, rw, rh, aspect)
    return x, y, rw, rh


def _grow(m: np.ndarray, x: int, y: int, w: int, h: int, aspect: float | None):
    H, W = m.shape
    if aspect is not None:
        # Agrandit uniformément autour du centre tant que tout reste valide.
        cx, cy = x + w / 2, y + h / 2
        lo, hi = h, H
        def ok(hh):
            ww = int(round(hh * aspect)); x0 = int(round(cx - ww / 2)); y0 = int(round(cy - hh / 2))
            if x0 < 0 or y0 < 0 or x0 + ww > W or y0 + hh > H:
                return None
            return (x0, y0, ww, hh) if m[y0:y0 + hh, x0:x0 + ww].all() else None
        best = ok(h) or (x, y, w, h)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            r = ok(mid)
            if r:
                lo, best = mid, r
            else:
                hi = mid - 1
        return best
    changed = True
    while changed:
        changed = False
        if x > 0 and m[y:y + h, x - 1].all():
            x -= 1; w += 1; changed = True
        if x + w < W and m[y:y + h, x + w].all():
            w += 1; changed = True
        if y > 0 and m[y - 1, x:x + w].all():
            y -= 1; h += 1; changed = True
        if y + h < H and m[y + h, x:x + w].all():
            h += 1; changed = True
    return x, y, w, h
