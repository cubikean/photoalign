"""Estimation de la transformation entre deux photos.

Pipeline :
1. Détection + appariement de points (SIFT par défaut, ou DISK + LightGlue si
   kornia/torch sont installés).
2. Estimation robuste avec MAGSAC++ (cv2.USAC_MAGSAC).
3. Raffinement sous-pixel optionnel par ECC (maximisation de corrélation),
   gardé seulement s'il reste cohérent avec l'estimation par points.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

MODELS = ("homography", "affine", "similarity", "translation")


@dataclass
class AlignResult:
    H: np.ndarray                      # 3x3, coordonnées "moving" -> "reference"
    model: str
    n_matches: int
    n_inliers: int
    rms_error: float                   # erreur de reprojection des inliers (px, pleine résolution)
    refined: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def inlier_ratio(self) -> float:
        return self.n_inliers / self.n_matches if self.n_matches else 0.0


# --------------------------------------------------------------------------- utils

def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def resize_max(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Réduit l'image pour que son plus grand côté fasse au plus max_side."""
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img, s


def _scale_mat(s: float) -> np.ndarray:
    return np.diag([s, s, 1.0])


def _rescale_H(H_small: np.ndarray, s_mov: float, s_ref: float) -> np.ndarray:
    """H calculée entre images réduites -> H en pleine résolution."""
    return np.linalg.inv(_scale_mat(s_ref)) @ H_small @ _scale_mat(s_mov)


def corner_shift(H1: np.ndarray, H2: np.ndarray, shape: tuple[int, int]) -> float:
    """Déplacement max des coins entre deux transformations (px)."""
    h, w = shape[:2]
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    a = cv2.perspectiveTransform(c, H1)
    b = cv2.perspectiveTransform(c, H2)
    return float(np.max(np.linalg.norm(a - b, axis=2)))


# ------------------------------------------------------------------ appariement

def _clahe(gray: np.ndarray) -> np.ndarray:
    # Égalisation locale : plus de points stables si l'exposition diffère entre les deux photos.
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def match_sift(ref_gray: np.ndarray, mov_gray: np.ndarray, ratio: float = 0.8,
               max_features: int = 10000) -> tuple[np.ndarray, np.ndarray]:
    """RootSIFT + kNN + test de ratio de Lowe + vérification croisée."""
    sift = cv2.SIFT_create(nfeatures=max_features, contrastThreshold=0.02)
    k1, d1 = sift.detectAndCompute(_clahe(ref_gray), None)
    k2, d2 = sift.detectAndCompute(_clahe(mov_gray), None)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)

    def root(d):  # RootSIFT (Arandjelović & Zisserman) : meilleur appariement que SIFT brut
        d = d / (np.abs(d).sum(axis=1, keepdims=True) + 1e-7)
        return np.sqrt(d).astype(np.float32)

    d1, d2 = root(d1), root(d2)
    index = dict(algorithm=1, trees=5)  # FLANN KD-tree
    flann = cv2.FlannBasedMatcher(index, dict(checks=64))
    fwd = flann.knnMatch(d2, d1, k=2)   # mov -> ref
    bwd = flann.knnMatch(d1, d2, k=1)   # ref -> mov
    best_bwd = {m[0].queryIdx: m[0].trainIdx for m in bwd if m}

    pts_ref, pts_mov = [], []
    for pair in fwd:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance and best_bwd.get(m.trainIdx) == m.queryIdx:
            pts_mov.append(k2[m.queryIdx].pt)
            pts_ref.append(k1[m.trainIdx].pt)
    return np.float32(pts_ref).reshape(-1, 2), np.float32(pts_mov).reshape(-1, 2)


def lightglue_available() -> bool:
    try:
        import kornia  # noqa: F401
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


_LG_CACHE: dict = {}


def match_lightglue(ref_gray: np.ndarray, mov_gray: np.ndarray,
                    max_features: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """DISK + LightGlue (kornia). Plus robuste que SIFT sur les gros changements
    (lumière, saison, objets déplacés). Nécessite torch + kornia."""
    import kornia.feature as KF
    import torch

    dev = torch.device("cuda" if torch.cuda.is_available() else
                       "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
                       else "cpu")
    if "disk" not in _LG_CACHE:
        _LG_CACHE["disk"] = KF.DISK.from_pretrained("depth").to(dev).eval()
        _LG_CACHE["lg"] = KF.LightGlueMatcher("disk").to(dev).eval()
    disk, lg = _LG_CACHE["disk"], _LG_CACHE["lg"]

    def prep(g):
        g = g[: g.shape[0] // 16 * 16, : g.shape[1] // 16 * 16]  # DISK veut des multiples de 16
        rgb = np.repeat(g[..., None], 3, axis=2).astype(np.float32) / 255.0
        return torch.from_numpy(rgb).permute(2, 0, 1)[None].to(dev)

    with torch.inference_mode():
        t1, t2 = prep(ref_gray), prep(mov_gray)
        f1 = disk(t1, max_features, pad_if_not_divisible=True)[0]
        f2 = disk(t2, max_features, pad_if_not_divisible=True)[0]
        kp1, kp2 = f1.keypoints, f2.keypoints
        lafs1 = KF.laf_from_center_scale_ori(kp1[None], torch.ones(1, len(kp1), 1, 1, device=dev))
        lafs2 = KF.laf_from_center_scale_ori(kp2[None], torch.ones(1, len(kp2), 1, 1, device=dev))
        hw1 = torch.tensor(t1.shape[2:], device=dev)
        hw2 = torch.tensor(t2.shape[2:], device=dev)
        _, idx = lg(f1.descriptors, f2.descriptors, lafs1, lafs2, hw1=hw1, hw2=hw2)
    idx = idx.cpu().numpy()
    if len(idx) == 0:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    return (kp1.cpu().numpy()[idx[:, 0]].astype(np.float32),
            kp2.cpu().numpy()[idx[:, 1]].astype(np.float32))


# ------------------------------------------------------------ estimation robuste

def _robust_methods() -> list[int]:
    """MAGSAC++ si dispo (OpenCV >= 4.5), sinon RANSAC classique."""
    return [m for m in (getattr(cv2, "USAC_MAGSAC", None), cv2.RANSAC) if m is not None]


def _estimate(pts_ref, pts_mov, model: str, thresh: float):
    if model == "homography":
        if len(pts_ref) < 4:
            return None, None
        for method in _robust_methods():
            try:
                return cv2.findHomography(pts_mov, pts_ref, method, thresh,
                                          maxIters=20000, confidence=0.9999)
            except cv2.error:
                continue
        return None, None
    if model in ("affine", "similarity"):
        if len(pts_ref) < 3:
            return None, None
        fn = cv2.estimateAffine2D if model == "affine" else cv2.estimateAffinePartial2D
        A = mask = None
        for method in _robust_methods():
            # OpenCV 4.x n'accepte pas MAGSAC dans estimateAffinePartial2D -> repli RANSAC
            try:
                A, mask = fn(pts_mov, pts_ref, method=method, ransacReprojThreshold=thresh,
                             maxIters=20000, confidence=0.9999, refineIters=20)
                break
            except cv2.error:
                continue
        return (None, None) if A is None else (np.vstack([A, [0, 0, 1]]), mask)
    if model == "translation":
        if len(pts_ref) < 1:
            return None, None
        d = pts_ref - pts_mov
        med = np.median(d, axis=0)
        mask = (np.linalg.norm(d - med, axis=1) < thresh).astype(np.uint8)
        t = d[mask.astype(bool)].mean(axis=0) if mask.any() else med
        return np.array([[1, 0, t[0]], [0, 1, t[1]], [0, 0, 1]], np.float64), mask[:, None]
    raise ValueError(model)


def _plausible(H: np.ndarray, shape) -> bool:
    """Rejette les homographies dégénérées (retournement, écrasement, perspective folle)."""
    if H is None or not np.all(np.isfinite(H)):
        return False
    A = H[:2, :2] / H[2, 2]
    det = np.linalg.det(A)
    if det <= 0 or not (1 / 8 < det < 8):
        return False
    h, w = shape[:2]
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    p = cv2.perspectiveTransform(c, H).reshape(-1, 2)
    if not cv2.isContourConvex(p.astype(np.float32)):
        return False
    # perspective : z doit rester positif sur toute l'image
    z = H[2, 0] * c[:, 0, 0] + H[2, 1] * c[:, 0, 1] + H[2, 2]
    return bool(np.all(z * np.sign(H[2, 2]) > 0))


# -------------------------------------------------------------------- ECC

def refine_ecc(ref_gray: np.ndarray, mov_gray: np.ndarray, H: np.ndarray, model: str,
               max_side: int = 1200) -> np.ndarray | None:
    """Raffinement dense pyramidal par ECC (Evangelidis & Psarakis).
    Retourne la nouvelle H pleine résolution, ou None si échec."""
    motion = {"homography": cv2.MOTION_HOMOGRAPHY, "affine": cv2.MOTION_AFFINE,
              "similarity": cv2.MOTION_EUCLIDEAN, "translation": cv2.MOTION_TRANSLATION}[model]
    r, s_r = resize_max(ref_gray, max_side)
    m, s_m = resize_max(mov_gray, max_side)
    # ECC estime warp tel que ref(x) ~ mov(W x) -> on lui donne l'inverse (ref -> mov)
    W = _scale_mat(s_m) @ np.linalg.inv(H) @ np.linalg.inv(_scale_mat(s_r))
    W = W / W[2, 2]
    if motion == cv2.MOTION_EUCLIDEAN:
        # ECC euclidien n'a pas d'échelle : on n'affine que si l'échelle est ~1
        if abs(np.sqrt(abs(np.linalg.det(W[:2, :2]))) - 1) > 0.02:
            motion = cv2.MOTION_AFFINE
    warp = W.astype(np.float32) if motion == cv2.MOTION_HOMOGRAPHY else W[:2].astype(np.float32)

    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
    r32, m32 = r.astype(np.float32), m.astype(np.float32)
    try:
        # deux niveaux : grossier (moitié) puis fin
        levels = [0.5, 1.0]
        for i, lv in enumerate(levels):
            if lv != 1.0:
                rr = cv2.resize(r32, None, fx=lv, fy=lv, interpolation=cv2.INTER_AREA)
                mm = cv2.resize(m32, None, fx=lv, fy=lv, interpolation=cv2.INTER_AREA)
                S = _scale_mat(lv).astype(np.float32)
                Wf = warp if warp.shape[0] == 3 else np.vstack([warp, [0, 0, 1]]).astype(np.float32)
                Wl = S @ Wf @ np.linalg.inv(S)
                wl = Wl if warp.shape[0] == 3 else Wl[:2]
                _, wl = cv2.findTransformECC(rr, mm, wl.astype(np.float32), motion, crit, None, 5)
                Wl = wl if wl.shape[0] == 3 else np.vstack([wl, [0, 0, 1]])
                Wf = np.linalg.inv(S) @ Wl @ S
                warp = (Wf if warp.shape[0] == 3 else Wf[:2]).astype(np.float32)
            else:
                _, warp = cv2.findTransformECC(r32, m32, warp, motion, crit, None, 5)
    except cv2.error:
        return None
    W = warp if warp.shape[0] == 3 else np.vstack([warp, [0, 0, 1]])
    H_new = np.linalg.inv(np.linalg.inv(_scale_mat(s_m)) @ W.astype(np.float64) @ _scale_mat(s_r))
    return H_new / H_new[2, 2]


# -------------------------------------------------------------------- API

def _collect_matches(ref_g, mov_g, matcher: str, max_side: int, warnings: list[str],
                     loose: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Correspondances en coordonnées pleine résolution. Plusieurs sources sont
    cumulées : MAGSAC++ trie ensuite le vrai du faux."""
    refs, movs = [], []

    def add(fn, side, **kw):
        r, sr = resize_max(ref_g, side)
        m, sm = resize_max(mov_g, side)
        a, b = fn(r, m, **kw)
        if len(a):
            refs.append(a / sr)
            movs.append(b / sm)

    use_lg = matcher == "lightglue" or (matcher == "auto" and lightglue_available())
    if use_lg:
        try:
            # LightGlue est entraîné ~1024 px ; plus grand = lent sur CPU sans gain net.
            add(match_lightglue, min(max_side, 1280))
        except Exception as e:  # poids non téléchargeables, etc.
            warnings.append(f"LightGlue indisponible ({e.__class__.__name__}: {e})")
    if matcher != "lightglue" or not refs:
        add(match_sift, max_side, ratio=0.9 if loose else 0.8)
        if loose:
            # deuxième échelle : aide quand les deux photos n'ont pas le même cadrage/zoom
            add(match_sift, max(800, max_side // 2), ratio=0.9)
    if not refs:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    return np.vstack(refs).astype(np.float32), np.vstack(movs).astype(np.float32)


def _fit(p_ref, p_mov, model, thresh, shape):
    """Essaie chaque modèle et choisit le plus complet qui reste fiable."""
    fits = {}
    for mdl in (["homography", "similarity"] if model == "auto" else [model]):
        H, mask = _estimate(p_ref, p_mov, mdl, thresh)
        if H is not None and _plausible(H, shape):
            fits[mdl] = (H, mask.ravel().astype(bool))
    if model != "auto":
        return (model, *fits[model]) if model in fits else None
    n = {k: int(v[1].sum()) for k, v in fits.items()}
    total = max(1, len(p_ref))

    def reliable(k, mini):
        # Sur des milliers de candidats, le hasard seul donne ~10 "inliers"
        # (2-3 %) : on exige soit beaucoup de points, soit une bonne proportion.
        c = n.get(k, 0)
        return c >= max(mini, 30) or (c >= mini and c / total >= 0.10)

    # Homographie (perspective) si assez de points pour la contraindre ;
    # sinon similitude (zoom + rotation + décalage). Jamais de translation seule
    # en auto : elle ne corrige pas une différence de distance et donnait une
    # sortie quasi identique à l'entrée.
    if reliable("homography", 15):
        return ("homography", *fits["homography"])
    if reliable("similarity", 10):
        return ("similarity", *fits["similarity"])
    return None


MIN_INLIERS = 8


def estimate_transform(ref: np.ndarray, mov: np.ndarray, model: str = "auto",
                       matcher: str = "auto", max_side: int = 2000,
                       ecc: bool = False, thresh: float | None = None) -> AlignResult:
    """Estime H telle que warpPerspective(mov, H) se superpose à ref."""
    ref_g, mov_g = to_gray(ref), to_gray(mov)
    warnings: list[str] = []
    if thresh is None:
        big = max(*ref_g.shape, *mov_g.shape)
        thresh = max(1.5, 2.0 * big / max_side) if big > max_side else 1.5

    p_ref, p_mov = _collect_matches(ref_g, mov_g, matcher, max_side, warnings)
    best = _fit(p_ref, p_mov, model, thresh, mov.shape) if len(p_ref) else None
    if best is None or best[2].sum() < 40:
        # peu de points : on élargit la recherche et on garde le meilleur
        p2r, p2m = _collect_matches(ref_g, mov_g, matcher, max_side, warnings, loose=True)
        p2r, p2m = np.vstack([p_ref, p2r]), np.vstack([p_mov, p2m])
        best2 = _fit(p2r, p2m, model, thresh * 1.5, mov.shape) if len(p2r) else None
        if best2 is not None and (best is None or best2[2].sum() > best[2].sum()):
            best, p_ref, p_mov = best2, p2r, p2m

    if best is None or best[2].sum() < MIN_INLIERS:
        found = 0 if best is None else int(best[2].sum())
        raise RuntimeError(
            f"Alignement impossible : seulement {found} points communs fiables "
            f"(sur {len(p_ref)} candidats). Les deux photos ont trop changé ou sont trop différentes "
            "pour un calage automatique. Solutions : installer LightGlue "
            "(pip install \".[lightglue]\"), ou caler à la main avec --manual.")

    mdl, H, inl = best
    proj = cv2.perspectiveTransform(p_mov[inl].reshape(-1, 1, 2), H).reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((proj - p_ref[inl]) ** 2, axis=1)))) if inl.any() else float("nan")

    if len(p_ref) and inl.sum() / len(p_ref) < 0.05:
        warnings.append(f"seulement {inl.sum() / len(p_ref):.0%} des correspondances sont cohérentes : "
                        "calage peu sûr, vérifie avec --overlay (ou --manual)")
    elif inl.sum() < 30:
        warnings.append(f"peu de points fiables ({inl.sum()}), vérifie le résultat")

    refined = False
    if ecc:
        H_ecc = refine_ecc(ref_g, mov_g, H, mdl)
        if H_ecc is not None and _plausible(H_ecc, mov.shape):
            # Garde-fou : ECC compare des pixels, or avant/après diffèrent par nature.
            # On n'accepte que s'il reste proche de l'estimation par points.
            shift = corner_shift(H, H_ecc, mov.shape)
            diag = float(np.hypot(*mov.shape[:2]))
            proj2 = cv2.perspectiveTransform(p_mov[inl].reshape(-1, 1, 2), H_ecc).reshape(-1, 2)
            rms2 = float(np.sqrt(np.mean(np.sum((proj2 - p_ref[inl]) ** 2, axis=1))))
            if shift < 0.01 * diag and rms2 <= rms * 1.05:
                H, rms, refined = H_ecc, rms2, True

    return AlignResult(H=H / H[2, 2], model=mdl, n_matches=len(p_ref), n_inliers=int(inl.sum()),
                       rms_error=rms, refined=refined, warnings=warnings)
