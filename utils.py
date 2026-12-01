"""Цветовая логика: признак формы игрока, модель газона, кластеризация ролей.

Все функции здесь работают без YOLO, поэтому их легко тестировать.
Цвета в признаках хранятся в OpenCV-Lab (L, a, b в диапазоне 0..255).
"""
from dataclasses import dataclass, field

import cv2
import numpy as np
from sklearn.cluster import KMeans

# Вес каналов Lab при сравнении цветов: яркость (L) меняется от теней и
# освещения, поэтому ей даём меньший вес, чем цветности (a, b).
LAB_WEIGHTS = np.array([0.6, 1.0, 1.0], dtype=np.float32)

# Роли
TEAM_A, TEAM_B, REFEREE = "Team A", "Team B", "Referee"


# --------------------------------------------------------------------------
# Газон
# --------------------------------------------------------------------------
@dataclass
class PitchModel:
    """Средний HSV-цвет газона в кадре (None, если газон не найден)."""
    hsv: np.ndarray | None = None

    def grass_mask(self, hsv_pixels):
        """hsv_pixels: (..., 3) uint8/float -> bool-маска травы."""
        if self.hsv is None:
            return np.zeros(hsv_pixels.shape[:-1], dtype=bool)
        h = hsv_pixels[..., 0].astype(np.float32)
        s = hsv_pixels[..., 1].astype(np.float32)
        v = hsv_pixels[..., 2].astype(np.float32)
        hg, sg, vg = self.hsv
        return (
            (np.abs(h - hg) <= 14)
            & (np.abs(s - sg) <= 70)
            & (np.abs(v - vg) <= 80)
        )


def estimate_pitch(frame, min_fraction=0.12):
    """Находит цвет газона по уменьшенному кадру.

    Берём пиксели зелёного оттенка, находим самый частый Hue (мода),
    потом медианные S и V среди пикселей рядом с этим Hue.
    """
    small = cv2.resize(frame, (192, 108), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).reshape(-1, 3)

    green = (
        (hsv[:, 0] >= 28) & (hsv[:, 0] <= 90)
        & (hsv[:, 1] >= 40) & (hsv[:, 2] >= 30)
    )
    if green.mean() < min_fraction:
        return PitchModel(None)

    g = hsv[green]
    hist = np.bincount(g[:, 0].astype(int), minlength=180)
    hue = float(np.argmax(hist))
    near = g[np.abs(g[:, 0].astype(np.float32) - hue) <= 10]
    return PitchModel(np.array(
        [hue, np.median(near[:, 1]), np.median(near[:, 2])],
        dtype=np.float32,
    ))


def stands_on_pitch(frame, box, pitch, min_grass=0.18):
    """True, если вокруг ног человека есть газон (отсекает зрителей,
    запасных и тренеров за бровкой). Если газон не найден — не фильтруем."""
    if pitch.hsv is None:
        return True

    x1, y1, x2, y2 = map(int, box)
    fh, fw = frame.shape[:2]
    h = y2 - y1
    ya = max(0, y2 - int(0.12 * h))
    yb = min(fh, y2 + int(0.25 * h) + 2)
    xa, xb = max(0, x1 - 4), min(fw, x2 + 4)

    if yb - ya < 3 or xb - xa < 3:
        return True  # ноги у края кадра — оставляем

    strip = cv2.cvtColor(frame[ya:yb, xa:xb], cv2.COLOR_BGR2HSV)
    return bool(pitch.grass_mask(strip).mean() >= min_grass)


# --------------------------------------------------------------------------
# Признак формы
# --------------------------------------------------------------------------
def shirt_feature(frame, box, pitch):
    """Доминирующий цвет майки в Lab или None, если бокс слишком мал."""
    x1, y1, x2, y2 = map(int, box)
    fh, fw = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(fw, x2), min(fh, y2)

    h, w = y2 - y1, x2 - x1
    if h < 24 or w < 8:
        return None

    # Торс: ниже головы, выше шорт, без рук по краям
    torso = frame[
        y1 + int(h * 0.20): y1 + int(h * 0.55),
        x1 + int(w * 0.25): x1 + int(w * 0.75),
    ]
    if torso.shape[0] < 4 or torso.shape[1] < 3:
        return None

    lab = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV).reshape(-1, 3)

    keep = ~pitch.grass_mask(hsv)
    # Вратарь в зелёной форме: если «травой» оказалось почти всё — берём всё
    if keep.mean() < 0.15:
        keep = np.ones_like(keep)
    px = lab[keep]

    # Mode-seeking: два раза пересчитываем медиану по ближайшим 60% пикселей
    centre = np.median(px, axis=0)
    for _ in range(2):
        d = np.linalg.norm((px - centre) * LAB_WEIGHTS, axis=1)
        px = px[d <= np.percentile(d, 60)]
        centre = np.median(px, axis=0)
    return centre


def lab_to_bgr(lab):
    pix = np.uint8([[np.clip(lab, 0, 255)]])
    b, g, r = cv2.cvtColor(pix, cv2.COLOR_LAB2BGR)[0, 0]
    return int(b), int(g), int(r)


def hex_to_lab(text):
    text = text.lstrip("#")
    r, g, b = (int(text[i:i + 2], 16) for i in (0, 2, 4))
    pix = np.uint8([[[b, g, r]]])
    return cv2.cvtColor(pix, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)


# --------------------------------------------------------------------------
# Кластеризация ролей
# --------------------------------------------------------------------------
@dataclass
class RoleModel:
    centers: np.ndarray                      # (k, 3) Lab
    roles: list                              # k ролей: Team A/Team B/Referee
    weights: np.ndarray = field(default=None)  # вес кластеров (для отладки)

    def predict(self, feats):
        feats = np.atleast_2d(feats).astype(np.float32)
        d = np.linalg.norm(
            (feats[:, None, :] - self.centers[None]) * LAB_WEIGHTS, axis=2
        )
        return d.argmin(axis=1)

    def role_of(self, feat):
        return self.roles[int(self.predict(feat)[0])]


def fit_role_model(feats, weights, n_clusters=4, referee_lab=None,
                   min_referee_share=0.005):
    """Обучает модель ролей на признаках ТРЕКОВ (не отдельных боксов).

    n_clusters=4: две команды + до двух «лишних» цветов (судья, вратари).
      * два самых тяжёлых кластера -> Team A / Team B;
      * если задан referee_lab — ближайший к нему из остальных -> Referee;
      * иначе самый тяжёлый из остальных -> Referee (судей несколько,
        они в одной форме, поэтому суммарно «тяжелее» одиночного вратаря);
      * остальные (обычно вратари) -> ближайшая команда по цвету.
    """
    feats = np.asarray(feats, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)

    if len(feats) < 6:
        raise RuntimeError(
            f"Слишком мало треков для кластеризации ({len(feats)}). "
            "Нужно видео, где игроки видны хотя бы пару секунд."
        )

    k = int(min(n_clusters, max(2, len(feats) // 3)))
    km = KMeans(n_clusters=k, n_init=20, random_state=42)
    km.fit(feats * LAB_WEIGHTS, sample_weight=weights)
    centers = km.cluster_centers_ / LAB_WEIGHTS

    labels = km.labels_
    cluster_weight = np.array(
        [weights[labels == c].sum() for c in range(k)]
    )
    order = np.argsort(-cluster_weight)

    roles = [None] * k
    roles[order[0]], roles[order[1]] = TEAM_A, TEAM_B
    others = [int(c) for c in order[2:]]

    referee = None
    if others:
        if referee_lab is not None:
            dist = [np.linalg.norm((centers[c] - referee_lab) * LAB_WEIGHTS)
                    for c in others]
            referee = others[int(np.argmin(dist))]
        elif cluster_weight[others[0]] / cluster_weight.sum() >= min_referee_share:
            referee = others[0]

    for c in others:
        if c == referee:
            roles[c] = REFEREE
        else:
            team_idx = [order[0], order[1]]
            dist = [np.linalg.norm((centers[c] - centers[t]) * LAB_WEIGHTS)
                    for t in team_idx]
            roles[c] = roles[team_idx[int(np.argmin(dist))]]

    return RoleModel(centers=centers, roles=roles, weights=cluster_weight)


def vote_track_role(feats, model):
    """Метка трека = взвешенное голосование по кадрам трека."""
    feats = np.asarray(feats, dtype=np.float32)
    clusters = model.predict(feats)
    votes = {}
    for c in clusters:
        votes[model.roles[c]] = votes.get(model.roles[c], 0) + 1
    return max(votes, key=votes.get)
