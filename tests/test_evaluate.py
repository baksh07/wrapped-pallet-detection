import numpy as np
import pandas as pd

from pallets.evaluate import box_iou, evaluate, operating_point, sweep


def make_gt():
    gt = pd.DataFrame([
        dict(image_id=1, gt_id="1_0", x1=0, y1=0, x2=10, y2=10),
        dict(image_id=1, gt_id="1_1", x1=20, y1=20, x2=30, y2=30),
        dict(image_id=2, gt_id="2_0", x1=0, y1=0, x2=10, y2=10),
    ])
    gt["wrapped"] = gt.gt_id.isin({"1_1"})
    return gt


PREDS = pd.DataFrame([
    dict(image_id=1, x1=0, y1=0, x2=10, y2=10, score=0.9),     # hits 1_0
    dict(image_id=1, x1=50, y1=50, x2=60, y2=60, score=0.8),   # false positive
    dict(image_id=2, x1=1, y1=1, x2=10, y2=10, score=0.3),     # hits 2_0 (IoU 0.81)
])


def test_box_iou():
    assert np.isclose(box_iou(np.array([0, 0, 10, 10.]), np.array([[0, 0, 10, 10.]]))[0], 1.0)
    assert np.isclose(box_iou(np.array([0, 0, 10, 10.]), np.array([[20, 20, 30, 30.]]))[0], 0.0)
    assert np.isclose(box_iou(np.array([0, 0, 10, 10.]), np.array([[5, 0, 15, 10.]]))[0], 50 / 150)


def test_recall_split_and_false_positives():
    r = evaluate(PREDS, make_gt(), thr=0.2)
    assert np.isclose(r["recall_all"], 2 / 3)
    assert r["recall_wrapped"] == 0.0 and r["recall_unwrapped"] == 1.0
    assert r["missed"] == ["1_1"] and len(r["fps"]) == 1 and r["fp_per_img"] == 0.5


def test_threshold_removes_low_scores():
    r = evaluate(PREDS, make_gt(), thr=0.5)
    assert sorted(r["missed"]) == ["1_1", "2_0"]


def test_duplicate_box_counts_once():
    dup = pd.concat([PREDS, PREDS.iloc[[0]].assign(score=0.85)])
    r = evaluate(dup, make_gt(), thr=0.2)
    assert np.isclose(r["recall_all"], 2 / 3) and len(r["fps"]) == 2


def test_operating_point_respects_fp_budget():
    curve = sweep(PREDS, make_gt(), [0.2, 0.5, 0.85])
    best = operating_point(curve, max_fp_per_img=0.0)
    assert best.fp_per_img == 0.0


def test_stack_match_accepts_box_around_whole_load():
    gt = make_gt().iloc[[0]].assign(x1=0, y1=90, x2=100, y2=100)       # pallet base: 100 wide, 10 high
    whole_load = pd.DataFrame([dict(image_id=1, x1=2, y1=0, x2=98, y2=101, score=0.9)])
    assert evaluate(whole_load, gt, 0.5, mode="iou")["recall_all"] == 0.0     # IoU about 0.1, strict match fails
    assert evaluate(whole_load, gt, 0.5, mode="stack")["recall_all"] == 1.0


def test_stack_match_rejects_box_on_shelf_above():
    gt = make_gt().iloc[[0]].assign(x1=0, y1=90, x2=100, y2=100)
    shelf_above = pd.DataFrame([dict(image_id=1, x1=0, y1=0, x2=100, y2=40, score=0.9)])
    assert evaluate(shelf_above, gt, 0.5, mode="stack")["recall_all"] == 0.0


def test_read_wrapped_ids_maps_sheet_numbers(tmp_path):
    from pallets.data import read_wrapped_ids
    gt = make_gt(); gt.insert(0, "idx", range(len(gt)))
    f = tmp_path / "w.txt"; f.write_text("# comment\n1, 2\n2_0  # trailing comment\n")
    assert read_wrapped_ids(f, gt) == {"1_1", "2_0"}


def test_nms_removes_overlapping_duplicates():
    from pallets.evaluate import nms
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30.]])
    scores = np.array([0.5, 0.9, 0.4])
    b, s = nms(boxes, scores, 0.5)
    assert len(b) == 2 and s[0] == 0.9 and list(b[1]) == [20, 20, 30, 30]


def test_detection_on_ignored_pallet_is_not_a_false_positive():
    from pallets.evaluate import evaluate
    gt = pd.DataFrame([dict(image_id=1, gt_id="1_0", x1=0, y1=0, x2=100, y2=100, wrapped=False)])
    preds = pd.DataFrame([dict(image_id=1, x1=0, y1=0, x2=100, y2=100, score=0.9),
                          dict(image_id=1, x1=300, y1=300, x2=340, y2=340, score=0.8),
                          dict(image_id=1, x1=600, y1=600, x2=700, y2=700, score=0.7)])
    ignore = pd.DataFrame([dict(image_id=1, x1=300, y1=300, x2=340, y2=340)])
    r = evaluate(preds, gt, 0.5, ignore=ignore)
    assert r["recall_all"] == 1.0 and r["ignored"] == 1 and len(r["fps"]) == 1
    assert len(evaluate(preds, gt, 0.5)["fps"]) == 2
