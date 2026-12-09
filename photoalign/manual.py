"""Calage manuel : l'utilisateur clique des points communs, puis le calcul
automatique affine le résultat autour de cette estimation."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .align import AlignResult, _estimate, _plausible, match_sift, resize_max, to_gray


def pick_points(ref: np.ndarray, mov: np.ndarray, title: str = "") -> tuple[np.ndarray, np.ndarray]:
    """Fenêtre matplotlib : clic gauche sur l'avant, puis sur le même détail dans l'après.
    Clic droit = annuler le dernier point. Entrée ou fermer la fenêtre = terminer."""
    try:
        import matplotlib
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise RuntimeError("Le mode --manual demande matplotlib :  pip install matplotlib") from e
    if matplotlib.get_backend().lower() == "agg":
        raise RuntimeError("Pas d'affichage graphique disponible pour --manual "
                           "(utilise --points avec un fichier JSON de points).")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 7))
    a1.imshow(cv2.cvtColor(ref, cv2.COLOR_BGR2RGB)); a1.set_title("RÉFÉRENCE (avant)")
    a2.imshow(cv2.cvtColor(mov, cv2.COLOR_BGR2RGB)); a2.set_title("À CALER (après)")
    for a in (a1, a2):
        a.set_axis_off()
    fig.suptitle((title + "\n" if title else "") +
                 "Clique un détail à gauche puis le même à droite (coins de fenêtres, angles du toit…). "
                 "4 paires ou plus, bien réparties. Clic droit = annuler, Entrée = terminer.", fontsize=10)
    fig.tight_layout()

    pts_ref: list[tuple[float, float]] = []
    pts_mov: list[tuple[float, float]] = []
    artists: list = []
    colors = plt.cm.tab10.colors

    def redraw_status():
        need = "gauche (avant)" if len(pts_ref) == len(pts_mov) else "droite (après)"
        fig.canvas.manager.set_window_title(f"photoalign — {len(pts_mov)} paire(s) — prochain clic : {need}")
        fig.canvas.draw_idle()

    def on_click(ev):
        if ev.button == 3:  # annuler
            if len(pts_ref) > len(pts_mov):
                pts_ref.pop()
            elif pts_mov:
                pts_mov.pop(); pts_ref.pop()
            else:
                return
            while len(artists) > len(pts_ref) + len(pts_mov):
                artists.pop().remove()
            redraw_status()
            return
        if ev.button != 1 or ev.xdata is None:
            return
        expecting_ref = len(pts_ref) == len(pts_mov)
        if expecting_ref and ev.inaxes is a1:
            pts_ref.append((ev.xdata, ev.ydata)); ax, i = a1, len(pts_ref) - 1
        elif not expecting_ref and ev.inaxes is a2:
            pts_mov.append((ev.xdata, ev.ydata)); ax, i = a2, len(pts_mov) - 1
        else:
            return
        c = colors[i % len(colors)]
        artists.append(ax.scatter([ev.xdata], [ev.ydata], s=80, facecolors="none", edgecolors=[c], linewidths=2))
        artists.append(ax.annotate(str(i + 1), (ev.xdata, ev.ydata), color=c, fontsize=12,
                                   xytext=(6, -6), textcoords="offset points", weight="bold"))
        redraw_status()

    def on_key(ev):
        if ev.key == "enter":
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    redraw_status()
    plt.show()

    n = len(pts_mov)
    return np.float32(pts_ref[:n]).reshape(-1, 2), np.float32(pts_mov).reshape(-1, 2)


def save_points(path: Path, pts_ref: np.ndarray, pts_mov: np.ndarray) -> None:
    path.write_text(json.dumps({"ref": pts_ref.tolist(), "mov": pts_mov.tolist()}, indent=1))


def load_points(path: Path) -> tuple[np.ndarray, np.ndarray]:
    d = json.loads(path.read_text())
    return np.float32(d["ref"]).reshape(-1, 2), np.float32(d["mov"]).reshape(-1, 2)


def transform_from_points(ref: np.ndarray, mov: np.ndarray, pts_ref: np.ndarray, pts_mov: np.ndarray,
                          refine: bool = True, max_side: int = 2000) -> AlignResult:
    """Transformation à partir des points cliqués, puis affinage guidé :
    on ne garde que les correspondances SIFT cohérentes avec le calage manuel."""
    n = len(pts_ref)
    if n < 2:
        raise RuntimeError("Il faut au moins 2 paires de points (4 pour corriger la perspective).")
    if n >= 4:
        H, _ = cv2.findHomography(pts_mov, pts_ref, 0)  # moindres carrés sur tous les points
        model = "homography"
        if H is None or not _plausible(H, mov.shape):
            H, model = None, "similarity"
    else:
        H, model = None, "similarity"
    if H is None:
        A, _ = cv2.estimateAffinePartial2D(pts_mov, pts_ref, method=cv2.LMEDS)
        if A is None:
            raise RuntimeError("Points incohérents, recommence le calage.")
        H = np.vstack([A, [0, 0, 1]])

    proj = cv2.perspectiveTransform(pts_mov.reshape(-1, 1, 2), H).reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((proj - pts_ref) ** 2, axis=1))))
    result = AlignResult(H=H / H[2, 2], model=model + " (manuel)", n_matches=n, n_inliers=n, rms_error=rms)
    if not refine:
        return result

    # Affinage guidé : les correspondances automatiques proches de la prédiction manuelle.
    rg, sr = resize_max(to_gray(ref), max_side)
    mg, sm = resize_max(to_gray(mov), max_side)
    a, b = match_sift(rg, mg, ratio=0.95)
    if len(a) < 8:
        return result
    a, b = a / sr, b / sm
    pred = cv2.perspectiveTransform(b.reshape(-1, 1, 2), H).reshape(-1, 2)
    tol = 0.03 * float(np.hypot(*ref.shape[:2]))
    keep = np.linalg.norm(pred - a, axis=1) < tol
    if keep.sum() < 15:
        return result
    H2, mask = _estimate(a[keep], b[keep], "homography" if model == "homography" else "similarity",
                         max(1.5, 2.0 / min(sr, sm)))
    if H2 is None or not _plausible(H2, mov.shape) or mask.sum() < 15:
        return result
    inl = mask.ravel().astype(bool)
    p2 = cv2.perspectiveTransform(b[keep][inl].reshape(-1, 1, 2), H2).reshape(-1, 2)
    rms2 = float(np.sqrt(np.mean(np.sum((p2 - a[keep][inl]) ** 2, axis=1))))
    return AlignResult(H=H2 / H2[2, 2], model=model + " (manuel + affiné)", n_matches=int(keep.sum()),
                       n_inliers=int(inl.sum()), rms_error=rms2)
