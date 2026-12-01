"""Синтетические тесты цветовой логики (не заменяют проверку на реальном видео)."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import (  # noqa: E402
    REFEREE, TEAM_A, TEAM_B,
    estimate_pitch, fit_role_model, shirt_feature, stands_on_pitch,
    vote_track_role,
)

rng = np.random.default_rng(0)

# BGR
WHITE, RED, BLACK = (235, 235, 235), (40, 40, 200), (25, 25, 25)
YELLOW_GK, PINK_GK = (30, 220, 230), (180, 90, 230)
SKIN, GRASS = (130, 160, 210), (60, 140, 60)


def make_frame():
    f = np.zeros((540, 960, 3), np.uint8)
    f[:] = GRASS
    f[:60] = (90, 80, 80)  # трибуны сверху
    noise = rng.integers(-18, 18, f.shape)
    return np.clip(f.astype(int) + noise, 0, 255).astype(np.uint8)


def draw_player(frame, x, y, shirt, h=90, w=34):
    """Игрок: голова, майка, шорты, ноги. Возвращает бокс."""
    def rect(a, b, color):
        cv2.rectangle(frame, (x, y + int(h * a)), (x + w, y + int(h * b)), color, -1)
    rect(0.00, 0.17, SKIN)
    rect(0.17, 0.55, shirt)
    rect(0.55, 0.72, (40, 40, 40))
    rect(0.72, 1.00, SKIN)
    # освещение/тени
    sh = rng.integers(-25, 25)
    frame[y:y + h, x:x + w] = np.clip(frame[y:y + h, x:x + w].astype(int) + sh, 0, 255)
    return (x, y, x + w, y + h)


def collect(shirt_color, n=12):
    pitch_frame = make_frame()
    pitch = estimate_pitch(pitch_frame)
    feats = []
    for i in range(n):
        f = make_frame()
        box = draw_player(f, 100 + i * 60, 200 + (i % 3) * 40, shirt_color)
        feats.append(shirt_feature(f, box, pitch))
    return feats


def test_pitch_detected():
    pitch = estimate_pitch(make_frame())
    assert pitch.hsv is not None
    assert 45 <= pitch.hsv[0] <= 70  # зелёный Hue


def test_crowd_filtered_players_kept():
    f = make_frame()
    pitch = estimate_pitch(f)
    player = draw_player(f, 400, 300, WHITE)
    crowd = draw_player(f, 400, 0, RED, h=40, w=18)  # на трибуне
    assert stands_on_pitch(f, player, pitch)
    assert not stands_on_pitch(f, crowd, pitch)


def test_roles_end_to_end():
    """A: белые, B: красные (Hue около 0/180), судья: чёрный, 2 вратаря."""
    feats, weights, truth = [], [], []
    spec = [(WHITE, TEAM_A, 10, 60), (RED, TEAM_B, 10, 60),
            (BLACK, REFEREE, 3, 50), (YELLOW_GK, TEAM_A, 1, 40),
            (PINK_GK, TEAM_B, 1, 40)]
    for color, role, n_tracks, frames_per in spec:
        for _ in range(n_tracks):
            feats.append(np.median(collect(color, 6), axis=0))
            weights.append(frames_per)
            truth.append(role)

    model = fit_role_model(feats, weights, n_clusters=4)
    pred = [vote_track_role([f], model) for f in feats]

    # A/B в кластеризации произвольны -> считаем лучшее из двух соответствий
    def acc(swap):
        m = {TEAM_A: TEAM_B, TEAM_B: TEAM_A, REFEREE: REFEREE}
        return np.mean([(m[p] if swap else p) == t for p, t in zip(pred, truth)])
    best = max(acc(False), acc(True))
    print("synthetic accuracy:", best)
    assert best >= 0.85

    # Белая и красная формы должны быть в разных командах, судья отдельно
    white = model.role_of(np.median(collect(WHITE, 6), axis=0))
    red = model.role_of(np.median(collect(RED, 6), axis=0))
    ref = model.role_of(np.median(collect(BLACK, 6), axis=0))
    assert white != red and ref == REFEREE


def test_yellow_player_is_not_referee():
    """Старый код: жёлтая форма == судья. Теперь жёлтая команда — команда."""
    YELLOW = (20, 215, 235)
    feats, weights = [], []
    for color, n in [(YELLOW, 10), (RED, 10), (BLACK, 3)]:
        for _ in range(n):
            feats.append(np.median(collect(color, 6), axis=0))
            weights.append(60)
    model = fit_role_model(feats, weights, n_clusters=3)
    yellow_role = model.role_of(np.median(collect(YELLOW, 6), axis=0))
    assert yellow_role in (TEAM_A, TEAM_B)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
