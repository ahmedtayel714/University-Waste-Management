"""Unit tests for the CPU-only parts of the pipeline (no GPU, dataset or YOLO weights needed)."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src.analysis.leaf_counter import count_leaves
from src.preprocessing.dataset_prep import discover_pairs, inspect_class_distribution, split_dataset
from src.preprocessing.hsv_mask import apply_mask_hard, apply_mask_soft, green_mask, green_pixel_ratio
from src.synthetic.compositor import compose_scene
from src.synthetic.cutout_extractor import cutout_from_polygon, parse_yolo_seg_line
from src.evaluation.metrics import compare_runs, load_results_csv, summarize_final_metrics

GREEN = (40, 180, 40)   # BGR
SOIL = (40, 80, 120)    # BGR, brown


def _scene_with_two_leaves():
    img = np.full((200, 200, 3), SOIL, dtype=np.uint8)
    cv2.circle(img, (60, 100), 25, GREEN, -1)
    cv2.circle(img, (140, 100), 25, GREEN, -1)
    return img


def test_green_mask_separates_vegetation_from_soil():
    img = _scene_with_two_leaves()
    mask = green_mask(img)
    assert mask.dtype == np.uint8 and set(np.unique(mask)) <= {0, 255}
    assert mask[100, 60] == 255 and mask[100, 140] == 255
    assert mask[10, 10] == 0


def test_hard_and_soft_masks():
    img = _scene_with_two_leaves()
    mask = green_mask(img)
    hard = apply_mask_hard(img, mask)
    soft = apply_mask_soft(img, mask)
    assert hard[10, 10].sum() == 0
    assert hard[100, 60].tolist() == img[100, 60].tolist()
    assert 0 < soft[10, 10].sum() < img[10, 10].sum()


def test_green_pixel_ratio():
    img = _scene_with_two_leaves()
    assert green_pixel_ratio(img, (45, 85, 75, 115)) > 0.9
    assert green_pixel_ratio(img, (0, 0, 20, 20)) == 0.0
    assert green_pixel_ratio(img, (500, 500, 600, 600)) == 0.0


def test_count_leaves_finds_two_blobs():
    result = count_leaves(_scene_with_two_leaves())
    assert result.count == 2
    assert result.label_map.shape == (200, 200)


def test_count_leaves_on_empty_image():
    result = count_leaves(np.full((50, 50, 3), SOIL, dtype=np.uint8))
    assert result.count == 0


def test_parse_yolo_seg_line_and_cutout():
    cls_id, poly = parse_yolo_seg_line("3 0.1 0.1 0.5 0.1 0.5 0.5", 200, 100)
    assert cls_id == 3
    assert poly.tolist() == [[20, 10], [100, 10], [100, 50]]
    rgba = cutout_from_polygon(np.zeros((100, 200, 3), np.uint8), poly)
    assert rgba.shape[2] == 4 and rgba[:, :, 3].max() == 255


def _write_dataset(root: Path, n=10):
    for i in range(n):
        cv2.imwrite(str(root / f"img{i}.jpg"), np.zeros((8, 8, 3), np.uint8))
        (root / f"img{i}.txt").write_text(f"{i % 2} 0.5 0.5 0.2 0.2\n")


def test_discover_and_split_dataset(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _write_dataset(src)
    pairs = discover_pairs(src)
    assert len(pairs) == 10
    assert inspect_class_distribution(pairs) == {0: 5, 1: 5}

    out = split_dataset(pairs, tmp_path / "out", seed=1)
    counts = {s: len(list((out / "images" / s).iterdir())) for s in ("train", "val", "test")}
    assert counts == {"train": 7, "val": 2, "test": 1}
    for lbl in (out / "labels").rglob("*.txt"):
        assert lbl.read_text().startswith("0 ")


def test_split_dataset_class_map_drops_unmapped(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _write_dataset(src, n=4)
    out = split_dataset(discover_pairs(src), tmp_path / "out", 0.5, 0.25, 0.25, class_id_map={1: 7})
    contents = [p.read_text().strip() for p in (out / "labels").rglob("*.txt")]
    assert sorted(contents) == ["", "", "7 0.5 0.5 0.2 0.2", "7 0.5 0.5 0.2 0.2"]


def test_discover_pairs_raises_when_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        discover_pairs(tmp_path)


@pytest.mark.parametrize("difficulty", ["easy", "medium", "hard", "pile", "scatter"])
def test_compose_scene_boxes_are_normalised(difficulty):
    bg = np.full((256, 256, 3), SOIL, dtype=np.uint8)
    leaf = np.zeros((40, 30, 4), np.uint8)
    leaf[..., :3] = GREEN
    leaf[5:35, 5:25, 3] = 255
    scene = compose_scene(bg, [leaf], waste_cutouts=[leaf], difficulty=difficulty, seed=0)
    assert scene.image.shape == bg.shape
    assert scene.boxes
    for cx, cy, bw, bh in scene.boxes:
        assert 0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1


def test_compose_scene_rejects_unknown_difficulty():
    with pytest.raises(ValueError):
        compose_scene(np.zeros((32, 32, 3), np.uint8), [np.zeros((8, 8, 4), np.uint8)], difficulty="extreme")


def _write_results(run_dir: Path, value: float):
    run_dir.mkdir(parents=True)
    pd.DataFrame({
        "epoch": [1, 2],
        "   metrics/precision(B)": [0.1, value],
        "metrics/recall(B)": [0.1, value],
        "metrics/mAP50(B)": [0.1, value],
        "metrics/mAP50-95(B)": [0.1, value],
    }).to_csv(run_dir / "results.csv", index=False)


def test_metrics_compare_runs(tmp_path):
    _write_results(tmp_path / "a", 0.5)
    _write_results(tmp_path / "b", 0.7)
    final = summarize_final_metrics(load_results_csv(tmp_path / "a"))
    assert final and all(v == 0.5 for v in final.values())
    result = compare_runs(tmp_path / "a", tmp_path / "b", str(tmp_path / "cmp.png"))
    assert (tmp_path / "cmp.png").exists()
    assert all(v == 0.7 for v in result["masked"].values())
