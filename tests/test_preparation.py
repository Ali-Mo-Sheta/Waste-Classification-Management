from pathlib import Path
from collections import Counter

import pytest

from src.data.preparation import _assert_no_stale_dataset_files, _assign_group_splits


def test_stale_output_replacement_only_removes_unexpected_dataset_files(
    tmp_path: Path,
) -> None:
    image = tmp_path / "train/images/stale.jpg"
    label = tmp_path / "train/labels/stale.txt"
    note = tmp_path / "notes.md"
    image.parent.mkdir(parents=True)
    label.parent.mkdir(parents=True)
    image.write_bytes(b"generated image")
    label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    note.write_text("preserve", encoding="utf-8")

    with pytest.raises(FileExistsError):
        _assert_no_stale_dataset_files(tmp_path, set())

    _assert_no_stale_dataset_files(tmp_path, set(), replace_stale=True)

    assert not image.exists()
    assert not label.exists()
    assert note.read_text(encoding="utf-8") == "preserve"


def test_group_splits_are_deterministic_balanced_and_keep_groups_together() -> None:
    items = []
    for class_id in range(6):
        for sample_index in range(40):
            items.append(
                {
                    "source_path": f"train/images/class_{class_id}_{sample_index}.jpg",
                    "class_counts": Counter({class_id: 1}),
                }
            )
    grouped_paths = (
        "train/images/class_0_0.jpg",
        "train/images/class_0_1.jpg",
    )
    reviews = {
        tuple(sorted(grouped_paths)): {"decision": "distinct_images"},
    }
    settings = {
        "seed": 42,
        "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "stratification_folds": 20,
    }

    splits, plan = _assign_group_splits(items, settings, reviews)
    repeat_splits, _ = _assign_group_splits(items, settings, reviews)

    assert splits == repeat_splits
    assert splits[grouped_paths[0]] == splits[grouped_paths[1]]
    assert plan["algorithm"] == "StratifiedGroupKFold"
    assert 0.68 <= sum(split == "train" for split in splits.values()) / len(splits) <= 0.72
    assert 0.14 <= sum(split == "val" for split in splits.values()) / len(splits) <= 0.16
    assert 0.14 <= sum(split == "test" for split in splits.values()) / len(splits) <= 0.16


def test_group_splits_remap_duplicate_candidates_to_the_canonical_image() -> None:
    items = []
    for class_id in range(6):
        for sample_index in range(40):
            items.append(
                {
                    "source_path": f"train/images/class_{class_id}_{sample_index}.jpg",
                    "class_counts": Counter({class_id: 1}),
                }
            )
    canonical = "train/images/class_0_0.jpg"
    duplicate = "train/images/class_0_1.jpg"
    related = "train/images/class_0_2.jpg"
    reviews = {
        tuple(sorted((canonical, duplicate))): {
            "decision": "duplicate",
            "canonical_path": canonical,
        },
        tuple(sorted((duplicate, related))): {"decision": "group_only"},
    }

    splits, _ = _assign_group_splits(items, {
        "seed": 42,
        "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "stratification_folds": 20,
    }, reviews)

    assert splits[canonical] == splits[related]
