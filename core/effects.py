"""HD 3D-shaded emoji sprite generator and fast SIMD particle effects for gesture reactions."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from core.gesture_engine import Gesture

REACTION_GESTURE_EMOJIS: dict[Gesture, tuple[str, ...]] = {
    Gesture.HEART: ("heart", "pink_heart", "heart", "sparkle"),
    Gesture.THUMBS_UP: ("thumbs_up", "thumbs_up", "star", "sparkle"),
    Gesture.LOVE: ("pink_heart", "heart", "sparkle"),
    Gesture.ROCK: ("fire", "fire", "star", "sparkle"),
    Gesture.PARTY: ("party", "sparkle", "star", "pink_heart"),
    Gesture.OK: ("ok", "sparkle", "star"),
    Gesture.MIDDLE_FINGER: ("middle_finger", "middle_finger", "middle_finger", "fire"),
}


@dataclass
class EmojiParticle:
    """Single animated floating emoji particle."""

    kind: str
    x: float
    y: float
    vx: float
    vy: float
    born_at: float
    lifetime: float
    base_scale: float
    sway_amp: float
    sway_freq: float
    sway_phase: float


def _cubic_bezier(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    steps: int = 28,
) -> np.ndarray:
    ts = np.linspace(0.0, 1.0, steps, endpoint=False)[:, None]
    u = 1.0 - ts
    return (u**3) * p0 + 3.0 * (u**2) * ts * p1 + 3.0 * u * (ts**2) * p2 + (ts**3) * p3


def _closed_bezier_poly(
    segments: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]],
    steps_per_seg: int = 26,
) -> np.ndarray:
    chunks = [
        _cubic_bezier(
            np.asarray(s[0], dtype=np.float32),
            np.asarray(s[1], dtype=np.float32),
            np.asarray(s[2], dtype=np.float32),
            np.asarray(s[3], dtype=np.float32),
            steps_per_seg,
        )
        for s in segments
    ]
    return np.round(np.vstack(chunks)).astype(np.int32)


def _shade_3d_shape(
    mask_u8: np.ndarray,
    base_bgr: tuple[int, int, int],
    highlight_bgr: tuple[int, int, int],
    shadow_bgr: tuple[int, int, int],
    spec_power: float = 24.0,
    spec_strength: float = 0.50,
    smooth_sigma: float = 16.0,
    crisp_mix: float = 0.0,
) -> np.ndarray:
    """Apply smooth 3D volumetric dome lighting and specular highlights to a binary mask."""
    h, w = mask_u8.shape
    binary = (mask_u8 > 127).astype(np.uint8)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5).astype(np.float32)
    max_d = float(dist.max())
    if max_d < 1e-3:
        return np.zeros((h, w, 4), dtype=np.uint8)

    dn = np.clip(dist / max_d, 0.0, 1.0)
    height = np.power(dn, 0.65)
    height = cv2.GaussianBlur(height, (0, 0), sigmaX=smooth_sigma, sigmaY=smooth_sigma)
    if crisp_mix > 0.0:
        height = (1.0 - crisp_mix) * height + crisp_mix * np.sqrt(dn)

    gy, gx = np.gradient(height)
    slope = 3.6
    nx, ny, nz = -gx * slope, -gy * slope, np.ones_like(gx)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx /= norm
    ny /= norm
    nz /= norm

    lx, ly, lz = -0.45, -0.58, 0.68
    ln = math.sqrt(lx * lx + ly * ly + lz * lz)
    lx, ly, lz = lx / ln, ly / ln, lz / ln
    diffuse = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)

    hx, hy, hz = lx, ly, lz + 1.0
    hn = math.sqrt(hx * hx + hy * hy + hz * hz)
    hx, hy, hz = hx / hn, hy / hn, hz / hn
    spec = np.power(np.clip(nx * hx + ny * hy + nz * hz, 0.0, 1.0), spec_power) * spec_strength
    rim = np.power(1.0 - nz, 2.2) * np.clip(nx * 0.5 + ny * 0.5, 0.0, 1.0) * 0.25

    base = np.array(base_bgr, dtype=np.float32)
    hi = np.array(highlight_bgr, dtype=np.float32)
    sh = np.array(shadow_bgr, dtype=np.float32)

    t_hi = np.clip((diffuse - 0.52) * 2.1, 0.0, 1.0)[..., None]
    t_sh = np.clip((0.52 - diffuse) * 1.9, 0.0, 1.0)[..., None]
    rgb = base * (1.0 - t_sh) + sh * t_sh
    rgb = rgb * (1.0 - t_hi) + hi * t_hi
    rgb = rgb + (spec + rim)[..., None] * 255.0

    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    out[:, :, 3] = mask_u8
    return out


def _composite_bgra_over(dst_bgra: np.ndarray, src_bgra: np.ndarray) -> np.ndarray:
    a_s = src_bgra[:, :, 3:4].astype(np.float32) / 255.0
    a_d = dst_bgra[:, :, 3:4].astype(np.float32) / 255.0
    a_o = a_s + a_d * (1.0 - a_s)
    safe_a = np.where(a_o > 1e-5, a_o, 1.0)
    rgb = (
        src_bgra[:, :, :3].astype(np.float32) * a_s
        + dst_bgra[:, :, :3].astype(np.float32) * a_d * (1.0 - a_s)
    ) / safe_a
    out = np.zeros_like(dst_bgra)
    out[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    out[:, :, 3:4] = np.clip(a_o * 255.0, 0, 255).astype(np.uint8)
    return out


def _add_drop_shadow(
    bgra: np.ndarray,
    dy: int = 7,
    sigma: float = 8.0,
    opacity: float = 0.40,
) -> np.ndarray:
    h, w = bgra.shape[:2]
    sh_alpha = np.zeros((h, w), dtype=np.float32)
    if dy > 0:
        sh_alpha[dy:, :] = bgra[:-dy, :, 3].astype(np.float32) / 255.0
    else:
        sh_alpha[:, :] = bgra[:, :, 3].astype(np.float32) / 255.0
    sh_alpha = cv2.GaussianBlur(sh_alpha, (0, 0), sigmaX=sigma, sigmaY=sigma) * opacity
    shadow = np.zeros_like(bgra)
    shadow[:, :, 3] = np.clip(sh_alpha * 255.0, 0, 255).astype(np.uint8)
    return _composite_bgra_over(shadow, bgra)


def _star4_mask(sz: int, cx: float, cy: float, ro: float, ri: float) -> np.ndarray:
    m = np.zeros((sz, sz), dtype=np.uint8)
    segs = [
        ((cx, cy - ro), (cx + ri * 0.3, cy - ri * 0.3), (cx + ri * 0.3, cy - ri * 0.3), (cx + ro, cy)),
        ((cx + ro, cy), (cx + ri * 0.3, cy + ri * 0.3), (cx + ri * 0.3, cy + ri * 0.3), (cx, cy + ro)),
        ((cx, cy + ro), (cx - ri * 0.3, cy + ri * 0.3), (cx - ri * 0.3, cy + ri * 0.3), (cx - ro, cy)),
        ((cx - ro, cy), (cx - ri * 0.3, cy - ri * 0.3), (cx - ri * 0.3, cy - ri * 0.3), (cx, cy - ro)),
    ]
    cv2.fillPoly(m, [_closed_bezier_poly(segs, 24)], 255, cv2.LINE_AA)
    return m


def _draw_heart_sprite(
    base_bgr: tuple[int, int, int],
    highlight_bgr: tuple[int, int, int],
    shadow_bgr: tuple[int, int, int],
    with_sparkle: bool = False,
) -> np.ndarray:
    sz = 256
    mask = np.zeros((sz, sz), dtype=np.uint8)
    segs = [
        ((128.0, 78.0), (128.0, 42.0), (76.0, 30.0), (50.0, 56.0)),
        ((50.0, 56.0), (22.0, 86.0), (34.0, 146.0), (128.0, 214.0)),
        ((128.0, 214.0), (222.0, 146.0), (234.0, 86.0), (206.0, 56.0)),
        ((206.0, 56.0), (180.0, 30.0), (128.0, 42.0), (128.0, 78.0)),
    ]
    cv2.fillPoly(mask, [_closed_bezier_poly(segs, 36)], 255, cv2.LINE_AA)
    sp = _shade_3d_shape(
        mask,
        base_bgr,
        highlight_bgr,
        shadow_bgr,
        spec_power=20.0,
        spec_strength=0.45,
        smooth_sigma=20.0,
    )

    gloss_a = np.zeros((sz, sz), dtype=np.uint8)
    cv2.ellipse(gloss_a, (82, 82), (24, 12), -36, 0, 360, 95, -1, cv2.LINE_AA)
    gloss_a = cv2.GaussianBlur(gloss_a, (0, 0), 8.0)
    gloss = np.full((sz, sz, 4), 255, dtype=np.uint8)
    gloss[:, :, 3] = np.minimum(gloss_a, mask)
    sp = _composite_bgra_over(sp, gloss)

    if with_sparkle:
        m_sk = np.maximum(_star4_mask(sz, 196, 62, 32, 15), _star4_mask(sz, 60, 188, 20, 9))
        sp_sk = _shade_3d_shape(
            m_sk,
            (75, 225, 255),
            (200, 252, 255),
            (25, 165, 240),
            spec_power=14.0,
            spec_strength=0.70,
            smooth_sigma=5.0,
        )
        sp = _composite_bgra_over(sp, _add_drop_shadow(sp_sk, dy=2, sigma=3.0, opacity=0.25))

    return cv2.resize(_add_drop_shadow(sp), (128, 128), interpolation=cv2.INTER_AREA)


def _draw_sparkle_sprite() -> np.ndarray:
    sz = 256
    m_all = np.maximum(
        _star4_mask(sz, 116, 132, 92, 42),
        np.maximum(_star4_mask(sz, 194, 62, 38, 18), _star4_mask(sz, 56, 196, 30, 14)),
    )
    sp = _shade_3d_shape(
        m_all,
        (55, 220, 255),
        (185, 252, 255),
        (15, 145, 235),
        spec_power=16.0,
        spec_strength=0.75,
        smooth_sigma=7.0,
        crisp_mix=0.35,
    )
    glow = np.zeros((sz, sz, 4), dtype=np.uint8)
    glow[:, :, :3] = (90, 235, 255)
    glow[:, :, 3] = cv2.GaussianBlur(m_all, (0, 0), 10.0) // 2
    sp = _composite_bgra_over(glow, sp)
    return cv2.resize(_add_drop_shadow(sp, dy=4, sigma=6.0, opacity=0.30), (128, 128), interpolation=cv2.INTER_AREA)


def _draw_star_sprite() -> np.ndarray:
    sz = 256
    cx, cy = 128.0, 134.0
    pts: list[tuple[float, float]] = []
    for i in range(10):
        ang = -math.pi / 2.0 + i * (math.pi / 5.0)
        r = 102.0 if i % 2 == 0 else 46.0
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    mask = np.zeros((sz, sz), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(np.asarray(pts)).astype(np.int32)], 255, cv2.LINE_AA)
    mask = cv2.GaussianBlur(mask, (0, 0), 3.0)
    _, mask = cv2.threshold(mask, 110, 255, cv2.THRESH_BINARY)
    mask = cv2.GaussianBlur(mask, (0, 0), 1.0)
    sp = _shade_3d_shape(
        mask,
        (30, 195, 255),
        (130, 245, 255),
        (10, 120, 225),
        spec_power=20.0,
        spec_strength=0.65,
        smooth_sigma=9.0,
        crisp_mix=0.40,
    )
    return cv2.resize(_add_drop_shadow(sp), (128, 128), interpolation=cv2.INTER_AREA)


def _draw_thumbs_up_sprite() -> np.ndarray:
    sz = 256
    hand_segs = [
        ((74.0, 110.0), (96.0, 98.0), (114.0, 62.0), (116.0, 40.0)),
        ((116.0, 40.0), (118.0, 24.0), (144.0, 24.0), (146.0, 44.0)),
        ((146.0, 44.0), (148.0, 66.0), (140.0, 86.0), (144.0, 96.0)),
        ((144.0, 96.0), (168.0, 94.0), (196.0, 96.0), (198.0, 114.0)),
        ((198.0, 114.0), (200.0, 128.0), (190.0, 134.0), (196.0, 140.0)),
        ((196.0, 140.0), (204.0, 152.0), (192.0, 162.0), (194.0, 168.0)),
        ((194.0, 168.0), (198.0, 180.0), (186.0, 190.0), (184.0, 196.0)),
        ((184.0, 196.0), (182.0, 212.0), (160.0, 218.0), (116.0, 216.0)),
        ((116.0, 216.0), (92.0, 214.0), (76.0, 206.0), (74.0, 194.0)),
        ((74.0, 194.0), (72.0, 160.0), (72.0, 130.0), (74.0, 110.0)),
    ]
    m_hand = np.zeros((sz, sz), dtype=np.uint8)
    cv2.fillPoly(m_hand, [_closed_bezier_poly(hand_segs, 22)], 255, cv2.LINE_AA)
    sp_hand = _shade_3d_shape(
        m_hand,
        (45, 195, 255),
        (120, 238, 255),
        (18, 125, 225),
        spec_power=22.0,
        spec_strength=0.45,
        smooth_sigma=12.0,
        crisp_mix=0.20,
    )

    creases = np.zeros((sz, sz, 4), dtype=np.uint8)
    for y_c, x_end in ((130, 192), (158, 190), (184, 182)):
        cv2.line(creases, (148, y_c), (x_end, y_c), (15, 105, 195, 175), 4, cv2.LINE_AA)
    sp_hand = _composite_bgra_over(sp_hand, creases)

    m_cuff = np.zeros((sz, sz), dtype=np.uint8)
    cuff_segs = [
        ((38.0, 112.0), (40.0, 102.0), (76.0, 102.0), (78.0, 112.0)),
        ((78.0, 112.0), (80.0, 152.0), (80.0, 188.0), (78.0, 208.0)),
        ((78.0, 208.0), (76.0, 218.0), (40.0, 218.0), (38.0, 208.0)),
        ((38.0, 208.0), (36.0, 170.0), (36.0, 140.0), (38.0, 112.0)),
    ]
    cv2.fillPoly(m_cuff, [_closed_bezier_poly(cuff_segs, 20)], 255, cv2.LINE_AA)
    sp_cuff = _shade_3d_shape(
        m_cuff,
        (225, 130, 45),
        (255, 185, 95),
        (145, 70, 20),
        spec_power=20.0,
        spec_strength=0.40,
        smooth_sigma=10.0,
    )
    cv2.circle(sp_cuff, (58, 192), 7, (235, 245, 255, 240), -1, cv2.LINE_AA)
    sp = _composite_bgra_over(sp_hand, sp_cuff)
    return cv2.resize(_add_drop_shadow(sp), (128, 128), interpolation=cv2.INTER_AREA)


def _draw_fire_sprite() -> np.ndarray:
    sz = 256
    outer_segs = [
        ((126.0, 24.0), (168.0, 72.0), (210.0, 118.0), (202.0, 166.0)),
        ((202.0, 166.0), (196.0, 206.0), (166.0, 228.0), (128.0, 228.0)),
        ((128.0, 228.0), (86.0, 228.0), (54.0, 202.0), (54.0, 158.0)),
        ((54.0, 158.0), (54.0, 116.0), (82.0, 92.0), (88.0, 66.0)),
        ((88.0, 66.0), (92.0, 92.0), (104.0, 96.0), (110.0, 74.0)),
        ((110.0, 74.0), (118.0, 50.0), (118.0, 34.0), (126.0, 24.0)),
    ]
    m_outer = np.zeros((sz, sz), dtype=np.uint8)
    cv2.fillPoly(m_outer, [_closed_bezier_poly(outer_segs, 24)], 255, cv2.LINE_AA)
    sp = _shade_3d_shape(
        m_outer,
        (20, 95, 255),
        (45, 165, 255),
        (15, 35, 195),
        spec_power=20.0,
        spec_strength=0.30,
        smooth_sigma=14.0,
    )

    mid_segs = [
        ((130.0, 82.0), (162.0, 116.0), (182.0, 146.0), (174.0, 180.0)),
        ((174.0, 180.0), (166.0, 208.0), (148.0, 220.0), (128.0, 220.0)),
        ((128.0, 220.0), (104.0, 220.0), (84.0, 198.0), (86.0, 166.0)),
        ((86.0, 166.0), (88.0, 134.0), (114.0, 108.0), (130.0, 82.0)),
    ]
    m_mid = np.zeros((sz, sz), dtype=np.uint8)
    cv2.fillPoly(m_mid, [_closed_bezier_poly(mid_segs, 24)], 255, cv2.LINE_AA)
    sp_mid = _shade_3d_shape(
        m_mid,
        (35, 190, 255),
        (90, 235, 255),
        (25, 125, 245),
        spec_power=18.0,
        spec_strength=0.40,
        smooth_sigma=12.0,
    )
    sp = _composite_bgra_over(sp, sp_mid)

    core_a = np.zeros((sz, sz), dtype=np.uint8)
    cv2.ellipse(core_a, (128, 184), (24, 34), 0, 0, 360, 240, -1, cv2.LINE_AA)
    core_a = cv2.GaussianBlur(core_a, (0, 0), 7.0)
    core = np.zeros((sz, sz, 4), dtype=np.uint8)
    core[:, :, :3] = (185, 250, 255)
    core[:, :, 3] = core_a
    sp = _composite_bgra_over(sp, core)
    return cv2.resize(_add_drop_shadow(sp), (128, 128), interpolation=cv2.INTER_AREA)


def _draw_party_sprite() -> np.ndarray:
    sz = 256
    m_cone = np.zeros((sz, sz), dtype=np.uint8)
    cone_segs = [
        ((42.0, 214.0), (60.0, 160.0), (78.0, 118.0), (94.0, 86.0)),
        ((94.0, 86.0), (122.0, 108.0), (148.0, 136.0), (170.0, 162.0)),
        ((170.0, 162.0), (132.0, 182.0), (88.0, 200.0), (42.0, 214.0)),
    ]
    cv2.fillPoly(m_cone, [_closed_bezier_poly(cone_segs, 22)], 255, cv2.LINE_AA)
    sp = _shade_3d_shape(
        m_cone,
        (45, 185, 255),
        (120, 235, 255),
        (20, 115, 215),
        spec_power=20.0,
        spec_strength=0.45,
        smooth_sigma=12.0,
    )

    stripes = np.zeros((sz, sz, 4), dtype=np.uint8)
    cv2.line(stripes, (66, 152), (116, 192), (90, 70, 245, 230), 14, cv2.LINE_AA)
    cv2.line(stripes, (84, 116), (144, 174), (215, 85, 245, 230), 14, cv2.LINE_AA)
    stripes[:, :, 3] = np.minimum(stripes[:, :, 3], m_cone)
    sp = _composite_bgra_over(sp, stripes)

    cv2.ellipse(sp, (132, 124), (52, 15), 44, 0, 360, (35, 55, 135, 240), -1, cv2.LINE_AA)
    cv2.ellipse(sp, (132, 124), (52, 15), 44, 0, 360, (55, 165, 245, 240), 4, cv2.LINE_AA)

    conf = np.zeros((sz, sz, 4), dtype=np.uint8)
    r1 = np.round(
        _cubic_bezier(np.array([134, 112]), np.array([154, 64]), np.array([178, 86]), np.array([196, 40]), 32)
    ).astype(np.int32)
    r2 = np.round(
        _cubic_bezier(np.array([148, 128]), np.array([186, 112]), np.array([194, 138]), np.array([224, 114]), 32)
    ).astype(np.int32)
    r3 = np.round(
        _cubic_bezier(np.array([118, 98]), np.array([116, 54]), np.array([142, 54]), np.array([146, 26]), 32)
    ).astype(np.int32)
    cv2.polylines(conf, [r1], False, (220, 85, 255, 255), 9, cv2.LINE_AA)
    cv2.polylines(conf, [r2], False, (105, 235, 115, 255), 9, cv2.LINE_AA)
    cv2.polylines(conf, [r3], False, (255, 205, 55, 255), 9, cv2.LINE_AA)
    for pt, rad, col in (
        ((176, 86), 10, (65, 225, 255)),
        ((216, 68), 9, (65, 90, 255)),
        ((198, 162), 9, (255, 195, 55)),
        ((92, 52), 8, (110, 240, 120)),
    ):
        cv2.circle(conf, pt, rad, (*col, 255), -1, cv2.LINE_AA)
    sp = _composite_bgra_over(sp, conf)
    return cv2.resize(_add_drop_shadow(sp), (128, 128), interpolation=cv2.INTER_AREA)


def _draw_ok_sprite() -> np.ndarray:
    sz = 256
    m_badge = np.zeros((sz, sz), dtype=np.uint8)
    cv2.circle(m_badge, (128, 128), 96, 255, -1, cv2.LINE_AA)
    sp = _shade_3d_shape(
        m_badge,
        (115, 210, 50),
        (175, 250, 120),
        (55, 135, 20),
        spec_power=24.0,
        spec_strength=0.48,
        smooth_sigma=20.0,
    )

    gloss_a = np.zeros((sz, sz), dtype=np.uint8)
    cv2.ellipse(gloss_a, (108, 72), (48, 20), -18, 0, 360, 85, -1, cv2.LINE_AA)
    gloss_a = cv2.GaussianBlur(gloss_a, (0, 0), 8.0)
    gloss = np.full((sz, sz, 4), 255, dtype=np.uint8)
    gloss[:, :, 3] = np.minimum(gloss_a, m_badge)
    sp = _composite_bgra_over(sp, gloss)

    m_chk = np.zeros((sz, sz), dtype=np.uint8)
    cv2.polylines(m_chk, [np.array([(78, 132), (112, 168), (182, 92)], dtype=np.int32)], False, 255, 22, cv2.LINE_AA)
    sp_chk = _shade_3d_shape(
        m_chk,
        (250, 255, 250),
        (255, 255, 255),
        (205, 235, 205),
        spec_power=18.0,
        spec_strength=0.35,
        smooth_sigma=4.0,
    )
    sp = _composite_bgra_over(sp, _add_drop_shadow(sp_chk, dy=4, sigma=4.0, opacity=0.25))
    return cv2.resize(_add_drop_shadow(sp), (128, 128), interpolation=cv2.INTER_AREA)


def _draw_middle_finger_sprite() -> np.ndarray:
    sz = 256
    hand_segs = [
        ((72.0, 204.0), (62.0, 174.0), (62.0, 134.0), (74.0, 114.0)),
        ((74.0, 114.0), (86.0, 100.0), (104.0, 102.0), (110.0, 108.0)),
        ((110.0, 108.0), (110.0, 74.0), (110.0, 46.0), (112.0, 32.0)),
        ((112.0, 32.0), (114.0, 16.0), (142.0, 16.0), (144.0, 32.0)),
        ((144.0, 32.0), (146.0, 46.0), (146.0, 74.0), (146.0, 110.0)),
        ((146.0, 110.0), (156.0, 104.0), (174.0, 108.0), (176.0, 126.0)),
        ((176.0, 126.0), (190.0, 124.0), (200.0, 136.0), (196.0, 156.0)),
        ((196.0, 156.0), (194.0, 186.0), (180.0, 212.0), (158.0, 224.0)),
        ((158.0, 224.0), (138.0, 234.0), (102.0, 234.0), (84.0, 222.0)),
        ((84.0, 222.0), (76.0, 216.0), (74.0, 210.0), (72.0, 204.0)),
    ]
    m_hand = np.zeros((sz, sz), dtype=np.uint8)
    cv2.fillPoly(m_hand, [_closed_bezier_poly(hand_segs, 22)], 255, cv2.LINE_AA)
    sp = _shade_3d_shape(
        m_hand,
        (45, 195, 255),
        (120, 238, 255),
        (18, 125, 225),
        spec_power=22.0,
        spec_strength=0.42,
        smooth_sigma=11.0,
        crisp_mix=0.22,
    )

    # Subtle knuckle crease on extended middle finger
    cv2.line(sp, (119, 68), (137, 68), (22, 125, 215, 110), 3, cv2.LINE_AA)

    # 3D-shaded curled finger pads (index, ring, pinky)
    for cx, cy, rx, ry in ((90, 128, 16, 22), (159, 130, 15, 22), (182, 148, 13, 19)):
        m_pad = np.zeros((sz, sz), dtype=np.uint8)
        cv2.ellipse(m_pad, (cx, cy), (rx, ry), 0, 0, 360, 255, -1, cv2.LINE_AA)
        sp_pad = _shade_3d_shape(
            m_pad,
            (50, 200, 255),
            (130, 240, 255),
            (20, 128, 220),
            spec_power=20.0,
            spec_strength=0.40,
            smooth_sigma=6.0,
        )
        sp = _composite_bgra_over(sp, _add_drop_shadow(sp_pad, dy=3, sigma=3.5, opacity=0.28))

    # Folded thumb across lower-left palm
    thumb_segs = [
        ((72.0, 174.0), (72.0, 152.0), (92.0, 140.0), (118.0, 146.0)),
        ((118.0, 146.0), (136.0, 150.0), (140.0, 172.0), (122.0, 178.0)),
        ((122.0, 178.0), (104.0, 182.0), (88.0, 188.0), (78.0, 184.0)),
        ((78.0, 184.0), (72.0, 180.0), (72.0, 178.0), (72.0, 174.0)),
    ]
    m_thumb = np.zeros((sz, sz), dtype=np.uint8)
    cv2.fillPoly(m_thumb, [_closed_bezier_poly(thumb_segs, 20)], 255, cv2.LINE_AA)
    sp_thumb = _shade_3d_shape(
        m_thumb,
        (55, 205, 255),
        (135, 242, 255),
        (22, 130, 225),
        spec_power=22.0,
        spec_strength=0.45,
        smooth_sigma=8.0,
    )
    sp = _composite_bgra_over(sp, _add_drop_shadow(sp_thumb, dy=4, sigma=4.0, opacity=0.35))
    return cv2.resize(_add_drop_shadow(sp), (128, 128), interpolation=cv2.INTER_AREA)


class EmojiEffectsEngine:
    """Spawns, animates, and SIMD-blends HD floating emoji sprites for gesture reactions."""

    def __init__(
        self,
        max_particles: int = 48,
        emit_interval: float = 0.11,
        time_provider: Callable[[], float] | None = None,
        seed: int | None = None,
    ) -> None:
        self.max_particles = max(8, max_particles)
        self.emit_interval = max(0.03, emit_interval)
        self._time_provider = time_provider or time.monotonic
        self._rng = random.Random(seed)

        self._sprites: dict[str, np.ndarray] = {
            "heart": _draw_heart_sprite((50, 40, 235), (125, 125, 255), (20, 12, 145), with_sparkle=False),
            "pink_heart": _draw_heart_sprite((165, 75, 250), (240, 185, 255), (110, 25, 175), with_sparkle=True),
            "sparkle": _draw_sparkle_sprite(),
            "star": _draw_star_sprite(),
            "thumbs_up": _draw_thumbs_up_sprite(),
            "fire": _draw_fire_sprite(),
            "party": _draw_party_sprite(),
            "ok": _draw_ok_sprite(),
            "middle_finger": _draw_middle_finger_sprite(),
        }
        # Quantized-size cache: (kind, size_px) -> (premul_fg_u8, alpha1_u8, inv_alpha3_u8)
        self._scaled_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._particles: list[EmojiParticle] = []
        self._last_gesture: Gesture = Gesture.NONE
        self._last_emit_time: float = -1e9

    @property
    def active_count(self) -> int:
        """Number of currently active particles."""
        return len(self._particles)

    def clear(self) -> None:
        """Remove all active emoji particles."""
        self._particles.clear()
        self._last_gesture = Gesture.NONE
        self._last_emit_time = -1e9

    def _get_scaled_buffers(
        self,
        kind: str,
        size_px: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        key = (kind, size_px)
        cached = self._scaled_cache.get(key)
        if cached is not None:
            return cached

        sprite = self._sprites.get(kind)
        if sprite is None:
            return None

        interp = cv2.INTER_AREA if size_px < sprite.shape[0] else cv2.INTER_CUBIC
        resized = cv2.resize(sprite, (size_px, size_px), interpolation=interp)
        alpha1 = resized[:, :, 3:4]
        alpha_f = alpha1.astype(np.float32) * (1.0 / 255.0)
        premul_fg = np.clip(resized[:, :, :3].astype(np.float32) * alpha_f, 0, 255).astype(np.uint8)
        inv_alpha3 = np.repeat(255 - alpha1, 3, axis=2)

        entry = (premul_fg, alpha1, inv_alpha3)
        self._scaled_cache[key] = entry
        return entry

    def _spawn(self, kind: str, x: float, y: float, now: float, burst: bool) -> None:
        if len(self._particles) >= self.max_particles:
            self._particles.pop(0)
        spread_x = 52.0 if burst else 32.0
        vx = self._rng.uniform(-44.0, 44.0) if burst else self._rng.uniform(-24.0, 24.0)
        vy = self._rng.uniform(-205.0, -120.0)
        self._particles.append(
            EmojiParticle(
                kind=kind,
                x=x + self._rng.uniform(-spread_x, spread_x),
                y=y + self._rng.uniform(-16.0, 14.0),
                vx=vx,
                vy=vy,
                born_at=now,
                lifetime=self._rng.uniform(1.20, 1.80),
                base_scale=self._rng.uniform(0.70, 1.12),
                sway_amp=self._rng.uniform(8.0, 24.0),
                sway_freq=self._rng.uniform(3.2, 5.5),
                sway_phase=self._rng.uniform(0.0, 2.0 * math.pi),
            )
        )

    def emit_for_gesture(
        self,
        gesture: Gesture,
        origin: tuple[int, int],
        now: float | None = None,
    ) -> int:
        """Spawn floating emojis when a supported reaction gesture is active."""
        choices = REACTION_GESTURE_EMOJIS.get(gesture)
        if not choices:
            self._last_gesture = gesture
            return 0

        ts = self._time_provider() if now is None else now
        is_new_activation = gesture != self._last_gesture
        self._last_gesture = gesture

        if is_new_activation:
            count = 7
            self._last_emit_time = ts
            for _ in range(count):
                kind = self._rng.choice(choices)
                self._spawn(kind, float(origin[0]), float(origin[1]), ts, burst=True)
            return count

        if (ts - self._last_emit_time) >= self.emit_interval:
            self._last_emit_time = ts
            kind = self._rng.choice(choices)
            self._spawn(kind, float(origin[0]), float(origin[1]), ts, burst=False)
            return 1

        return 0

    def reset_gesture_streak(self) -> None:
        """Mark the current reaction gesture as ended so the next one bursts cleanly."""
        self._last_gesture = Gesture.NONE

    def update_and_render(
        self,
        frame_bgr: np.ndarray,
        now: float | None = None,
        minimal: bool = False,
    ) -> np.ndarray:
        """Advance particle physics and alpha-blend visible HD emojis onto `frame_bgr`."""
        _ = minimal
        if not self._particles:
            return frame_bgr

        ts = self._time_provider() if now is None else now
        h, w = frame_bgr.shape[:2]
        alive: list[EmojiParticle] = []

        for p in self._particles:
            age = ts - p.born_at
            if age < 0.0 or age >= p.lifetime:
                continue
            alive.append(p)

            progress = age / p.lifetime
            if age < 0.14:
                pop = 0.45 + 0.65 * (age / 0.14)
            elif age < 0.24:
                pop = 1.10 - 0.10 * ((age - 0.14) / 0.10)
            else:
                pop = 1.0

            alpha_fade = 1.0 if progress < 0.62 else max(0.0, 1.0 - (progress - 0.62) / 0.38)
            if alpha_fade <= 0.02:
                continue

            cx = p.x + p.vx * age + p.sway_amp * math.sin(age * p.sway_freq + p.sway_phase)
            cy = p.y + p.vy * age

            # Quantize to multiples of 4px so scaled HD sprite buffers hit the cache.
            raw_size = int(round(72 * p.base_scale * pop))
            draw_size = max(24, min(108, ((raw_size + 2) // 4) * 4))
            buffers = self._get_scaled_buffers(p.kind, draw_size)
            if buffers is None:
                continue
            premul_fg, alpha1, inv_alpha3 = buffers

            x1 = int(round(cx - draw_size / 2))
            y1 = int(round(cy - draw_size / 2))
            x2 = x1 + draw_size
            y2 = y1 + draw_size

            sx1 = max(0, -x1)
            sy1 = max(0, -y1)
            sx2 = draw_size - max(0, x2 - w)
            sy2 = draw_size - max(0, y2 - h)
            fx1 = max(0, x1)
            fy1 = max(0, y1)
            fx2 = min(w, x2)
            fy2 = min(h, y2)

            if fx2 <= fx1 or fy2 <= fy1 or sx2 <= sx1 or sy2 <= sy1:
                continue

            fg_slice = premul_fg[sy1:sy2, sx1:sx2]
            roi = frame_bgr[fy1:fy2, fx1:fx2]

            if alpha_fade >= 0.98:
                inv_slice = inv_alpha3[sy1:sy2, sx1:sx2]
                bg = cv2.multiply(roi, inv_slice, scale=1.0 / 255.0)
                cv2.add(bg, fg_slice, dst=roi)
            else:
                a_u16 = int(round(alpha_fade * 256.0))
                a_slice = alpha1[sy1:sy2, sx1:sx2].astype(np.uint16)
                alpha_faded = (a_slice * a_u16 + 128) >> 8
                inv_faded = 256 - alpha_faded
                blended = (
                    roi.astype(np.uint16) * inv_faded + fg_slice.astype(np.uint16) * a_u16
                ) >> 8
                roi[:] = np.clip(blended, 0, 255).astype(np.uint8)

        self._particles = alive
        return frame_bgr
