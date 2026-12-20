import itertools, random
import x_ranking as X


def _race(p_win):
    perms = [tuple(int(c) for c in p.split("-")) for p in X.MODEL_PERMS]
    tri = []
    for a, b, c in perms:
        pa = p_win[a - 1]
        pb = p_win[b - 1] / (1 - pa)
        pc = p_win[c - 1] / (1 - pa - p_win[b - 1])
        tri.append(pa * pb * pc)
    return tri


def test_mark4_lowers_lane4_keeps_lane1_and_sum():
    pw = [0.30, 0.15, 0.12, 0.25, 0.12, 0.06]
    tri = _race(pw)
    new, npw = X._adjust_mark4(tri, pw)
    assert abs(sum(new) - 1) < 1e-9
    h = lambda t, L: sum(p for perm, p in zip(X.MODEL_PERMS, t) if perm[0] == str(L))
    assert abs(h(new, 1) - h(tri, 1)) < 1e-12
    assert h(new, 4) < h(tri, 4)
    assert npw[0] == pw[0] and npw[3] < pw[3]
    assert abs(sum(npw) - 1) < 1e-6


def test_mark4_not_applied_when_lane1_strong_or_other_mark():
    pw = [0.55, 0.10, 0.08, 0.15, 0.08, 0.04]
    tri = _race(pw)
    assert X._adjust_mark4(tri, pw) == (tri, pw)
    pw2 = [0.30, 0.25, 0.12, 0.15, 0.12, 0.06]
    tri2 = _race(pw2)
    assert X._adjust_mark4(tri2, pw2) == (tri2, pw2)
