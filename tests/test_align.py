import cv2
import numpy as np
import pytest

from photoalign.align import corner_shift, estimate_transform
from photoalign.crop import largest_valid_rect
from photoalign.pipeline import Options, align_set, find_pairs, load_image


def scene(h=900, w=1200, seed=0):
    """Scène synthétique texturée (bruit multi-échelle + formes + texte)."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32)
    for k in (3, 9, 31, 81):
        n = rng.random((h // k + 2, w // k + 2, 3)).astype(np.float32)
        img += cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    img = (img / img.max() * 200).astype(np.uint8)
    for _ in range(60):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        if rng.random() < 0.5:
            cv2.circle(img, (x, y), int(rng.integers(5, 60)), c, -1)
        else:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(10, 120)), y + int(rng.integers(10, 120))), c, -1)
    for i in range(8):
        cv2.putText(img, f"MUR {i} 2026", (int(rng.integers(0, w - 200)), int(rng.integers(30, h))),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    return img


def make_after(ref, H_true, change=True):
    """Simule la photo 'après' : autre point de vue (inverse de H_true) + contenu modifié + exposition."""
    h, w = ref.shape[:2]
    after = cv2.warpPerspective(ref, np.linalg.inv(H_true), (w, h), borderMode=cv2.BORDER_REFLECT)
    if change:
        cv2.rectangle(after, (500, 300), (800, 600), (40, 160, 40), -1)  # "travaux"
        after = cv2.convertScaleAbs(after, alpha=1.15, beta=12)           # exposition différente
        after = cv2.GaussianBlur(after, (3, 3), 0)
        noise = np.random.default_rng(1).normal(0, 3, after.shape)
        after = np.clip(after + noise, 0, 255).astype(np.uint8)
    return after


H_CASES = {
    "translation": np.array([[1, 0, 35], [0, 1, -22], [0, 0, 1]], float),
    "rot_scale": cv2.getRotationMatrix2D((600, 450), 4.0, 1.06),
    "perspective": np.array([[1.03, 0.04, -20], [-0.02, 0.98, 15], [4e-5, -3e-5, 1]], float),
}


@pytest.mark.parametrize("name", list(H_CASES))
def test_recovers_transform(name):
    H = H_CASES[name]
    if H.shape == (2, 3):
        H = np.vstack([H, [0, 0, 1]])
    ref = scene()
    after = make_after(ref, H)
    res = estimate_transform(ref, after, matcher="sift")
    err = corner_shift(res.H, H, ref.shape)
    assert err < 1.5, f"{name}: erreur coin {err:.2f}px ({res})"


def test_largest_rect_simple():
    m = np.zeros((100, 200), np.uint8)
    m[10:90, 20:180] = 1
    m[50:60, 20:40] = 0
    x, y, w, h = largest_valid_rect(m)
    assert m[y:y + h, x:x + w].all()
    assert w * h >= 140 * 80


def test_largest_rect_aspect():
    m = np.zeros((300, 300), np.uint8)
    cv2.fillConvexPoly(m, np.int32([[20, 40], [280, 10], [290, 270], [10, 290]]), 1)
    x, y, w, h = largest_valid_rect(m, aspect=16 / 9)
    assert m[y:y + h, x:x + w].all()
    assert abs(w / h - 16 / 9) < 0.02
    assert w * h > 0.4 * m.sum()


def test_pipeline_end_to_end(tmp_path):
    ref = scene()
    after = make_after(ref, np.vstack([H_CASES["rot_scale"], [0, 0, 1]]))
    cv2.imwrite(str(tmp_path / "salon_avant.jpg"), ref)
    cv2.imwrite(str(tmp_path / "salon_apres.jpg"), after)
    pairs = find_pairs(tmp_path)
    assert len(pairs) == 1
    outs = align_set(list(pairs[0]), tmp_path / "out", Options(matcher="sift", overlay=True), log=lambda *a: None)
    a, b = load_image(outs[0]), load_image(outs[1])
    assert a.shape == b.shape
    # hors zone modifiée, les deux sorties doivent coïncider (différence faible)
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    gb = cv2.normalize(gb, None, 0, 255, cv2.NORM_MINMAX)
    ga = cv2.normalize(ga, None, 0, 255, cv2.NORM_MINMAX)
    ncc = cv2.matchTemplate(ga[:200, :300], gb[:200, :300], cv2.TM_CCOEFF_NORMED)[0, 0]
    assert ncc > 0.9
    assert (tmp_path / "out" / "salon_apres_overlay.jpg").exists()


@pytest.mark.parametrize("model", ["similarity", "affine", "translation"])
def test_simple_models(model):
    H = np.array([[1, 0, 35], [0, 1, -22], [0, 0, 1]], float)
    ref = scene()
    res = estimate_transform(ref, make_after(ref, H), model=model, matcher="sift")
    assert res.model == model
    assert corner_shift(res.H, H, ref.shape) < 1.5


def test_auto_never_returns_identity_on_zoom():
    """Régression : avec peu de points, auto retombait sur une translation (sortie ~ entrée)."""
    ref = scene(seed=3)
    H = np.array([[1.6, 0.02, -350], [-0.01, 1.6, -260], [2e-5, 0, 1]], float)
    res = estimate_transform(ref, make_after(ref, H, change=False), matcher="sift")
    assert res.model in ("homography", "similarity")
    assert corner_shift(res.H, H, ref.shape) < 3


def test_unalignable_raises():
    rng = np.random.default_rng(5)  # deux textures sans rapport
    a, b = (cv2.GaussianBlur((rng.random((600, 800, 3)) * 255).astype(np.uint8), (0, 0), 3) for _ in range(2))
    with pytest.raises(RuntimeError, match="Alignement impossible"):
        estimate_transform(a, b, matcher="sift")


def test_manual_points_refined():
    from photoalign.manual import transform_from_points
    ref = scene(seed=4)
    H = np.array([[1.2, 0.03, -100], [-0.02, 1.18, -60], [1e-5, 2e-5, 1]], float)
    mov = make_after(ref, H)
    pm = np.float32([[150, 120], [1000, 140], [980, 780], [170, 760]])
    pr = cv2.perspectiveTransform(pm.reshape(-1, 1, 2), H).reshape(-1, 2)
    pr += np.random.default_rng(0).normal(0, 4, pr.shape).astype(np.float32)  # clics imprécis
    res = transform_from_points(ref, mov, pr, pm)
    assert "affiné" in res.model
    assert corner_shift(res.H, H, ref.shape) < 1.5
