import numpy as np
from facemovie import (TEMPLATE, align, landmark_matrix, morph_frame, morph_points, pick_diverse, triangulate,
                       turn)


def test_align_centers_face():
    img = np.zeros((400, 600, 3), np.uint8)
    img[100:200, 400:480] = 255  # "face"
    out = align(img, (400, 100, 480, 200), 300, 300, 0.4)
    ys, xs = np.nonzero(out[:, :, 0] > 127)
    assert abs(xs.mean() - 150) < 2 and abs(ys.mean() - 135) < 2
    assert abs((ys.max() - ys.min() + 1) - 120) < 3


def test_blur_fills_borders():
    img = np.full((400, 600, 3), 200, np.uint8)
    out = align(img, (400, 100, 480, 200), 300, 300, 0.4, blur=True)  # photo doesn't cover the whole frame
    assert out.min() > 100  # no black borders
    assert abs(int(out[150, 150, 0]) - 200) <= 1  # the photo itself unchanged


def test_landmarks_map_to_fixed_eyes():
    # tilted, scaled and shifted "face" -> eyes must land in the same spot
    a = np.radians(25)
    rot = np.float32([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    lm = TEMPLATE @ rot.T * 70 + (230, 180)
    m = landmark_matrix(lm, 300, 300, 0.4)
    out = np.c_[lm, np.ones(5)] @ m.T
    # eyes level at y=120, centered, 0.4*0.4*300=48 apart
    assert np.allclose(out[:2], [(126, 120), (174, 120)], atol=0.5)


def test_turn():
    assert turn(TEMPLATE) < 0.01
    profile = TEMPLATE.copy()
    profile[2, 0] = 0.45  # nose almost at the eye
    assert turn(profile) > 0.4


def test_pick_diverse():
    r = [("a", "2024-05-01T12:00:00+00:00"), ("b", "2024-05-01T12:00:05+00:00"),  # burst shots
         ("c", "2024-05-01T12:01:00Z"), ("d", "2024-05-10T09:00:00+00:00"), ("e", "2024-05-20T09:00:00.123+00:00")]
    assert pick_diverse(r, 2, 12) == ["a", "d"]
    assert pick_diverse(r, 3, 12) == ["a", "d", "e"]
    assert pick_diverse(r[:3], 2, 12) == ["a", "b"]  # no distinct moments -> fill with the best


def test_morph_identity_and_midpoint():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (120, 160, 3), np.uint8)
    lm = rng.uniform(40, 100, (468, 2)).astype(np.float32)
    p = morph_points(lm, 160, 120)
    tris = triangulate(p, 160, 120)
    assert len(tris) > 400 and tris.max() < len(p)
    # same image and same points -> morph leaves the image unchanged
    out = morph_frame(img, p, img, p, tris, 0.5)
    assert np.abs(out.astype(int) - img).mean() < 2


if __name__ == "__main__":
    test_morph_identity_and_midpoint()
    test_blur_fills_borders()
    test_align_centers_face()
    test_landmarks_map_to_fixed_eyes()
    test_turn()
    test_pick_diverse()
    print("ok")
