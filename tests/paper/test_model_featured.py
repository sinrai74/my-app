"""危険な1号艇の注目選手（◎○▲）を新しいモデルの確率で付ける（2026-12-17）。"""
import x_ranking as xr


def _tri_for(pw):
    # 1着の確率に比例した簡単な3連単（合計1）
    tri = []
    for perm in xr.MODEL_PERMS:
        a, b, c = (int(x) for x in perm.split("-"))
        rest = [i for i in range(1, 7) if i != a]
        tri.append(pw[a - 1] * pw[b - 1] / sum(pw[i - 1] for i in rest)
                   * pw[c - 1] / sum(pw[i - 1] for i in rest if i != b))
    return tri


def test_marks_follow_model():
    pw = [0.14, 0.12, 0.12, 0.36, 0.25, 0.01]
    tri = _tri_for(pw)
    pr = {"p1": pw[0], "p_win": pw, "in2": xr._place_probs(tri, 2), "in3": xr._place_probs(tri, 3), "top10": []}
    d = {"venue_num": 14, "race": 6, "score": 56,
         "boats_course_st": [{"lane": i, "name": f"選手{i}"} for i in range(1, 7)],
         "featured_boats": [{"lane": 2, "name": "選手2", "mark": "◎", "top1": 18.1}]}
    xr._apply_model_scores([d], [], {(14, 6): pr}, "model", "index")
    fb = d["featured_boats"]
    assert [f["lane"] for f in fb] == [4, 5, 2] and [f["mark"] for f in fb] == ["◎", "○", "▲"]
    assert fb[0]["top1"] == 36.0 and fb[0]["name"] == "選手4"
    assert d["featured_boats_index"][0]["lane"] == 2
    assert abs(sum(v["top1"] for v in d["model_place"].values()) - 100) < 0.5
    assert all(v["top1"] <= v["top2"] <= v["top3"] for v in d["model_place"].values())


def test_index_order_keeps_old_marks():
    d = {"venue_num": 14, "race": 6, "score": 56, "featured_boats": [{"lane": 2, "mark": "◎"}]}
    xr._apply_model_scores([d], [], {}, "index", "index")
    assert d["featured_boats"][0]["lane"] == 2 and "model_place" not in d
