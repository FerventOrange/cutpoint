"""Box overlap helpers of the 360 QA (``cutpoint.pano.boxes``, A369)."""

from __future__ import annotations

import numpy as np

from cutpoint.pano import boxes as B


def test_iou_and_share_of_the_smaller_box() -> None:
    a = np.array([[0.0, 0.0, 0.4, 0.4]])
    b = np.array([[0.2, 0.2, 0.6, 0.6], [0.1, 0.1, 0.2, 0.2], [0.5, 0.5, 0.5, 0.9]])
    assert np.allclose(B.iou(a, b), [[0.04 / 0.28, 0.01 / 0.16, 0.0]])
    assert np.allclose(B.overlap(a, b), [[0.04 / 0.16, 1.0, 0.0]])  # empty box: 0


def _greedy(frames: np.ndarray, scores: np.ndarray, boxes: np.ndarray, thr: float) -> list:
    """Pairwise greedy NMS, one box pair at a time (the reference)."""
    keep = [True] * len(frames)
    order = sorted(range(len(frames)), key=lambda i: (frames[i], -scores[i]))
    for x, i in enumerate(order):
        for j in order[x + 1 :]:
            if keep[i] and keep[j] and frames[i] == frames[j]:
                keep[j] = B.iou(boxes[i : i + 1], boxes[j : j + 1])[0, 0] <= thr
    return keep


def test_nms_suppresses_within_each_frame_only() -> None:
    rng = np.random.default_rng(3)
    for _ in range(30):
        n = int(rng.integers(0, 14))
        frames = rng.integers(0, 3, n).astype(float)
        scores = rng.uniform(0, 1, n)
        lo = rng.uniform(0, 0.6, (n, 2))
        boxes = np.c_[lo, lo + rng.uniform(0.05, 0.4, (n, 2))]
        assert B.nms(frames, scores, boxes, 0.45).tolist() == _greedy(frames, scores, boxes, 0.45)


def test_a_friends_box_around_a_small_self_box_is_not_the_wearers_duplicate() -> None:
    """E36: the wearer's duplicate (a head and shoulders box about twice the self-tagged lower
    half) is suppressed; a friend's much larger box that merely holds a small self box is not."""
    selfb = np.array([[0.40, 0.50, 0.60, 0.98]])
    dup = np.array([[0.39, 0.03, 0.60, 0.98]])  # 0.21 x 0.95 around 0.20 x 0.48
    friend = np.array([[0.30, 0.00, 0.99, 1.00]])  # a big box holding the small self box
    inside = np.array([[0.45, 0.60, 0.55, 0.90]])  # smaller than the self box, inside it
    for box, want in ((dup, True), (friend, False), (inside, True)):
        assert B.duplicates(box, selfb, 0.5)[0, 0] == want
    assert B.SELF_DUPLICATE_MAX_RATIO == 3.0
