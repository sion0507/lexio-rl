import json

import pytest

from lexio_rl.smart_experiments import choose_candidate, deal_means, final_validation, source_fingerprint


def test_rotation_is_the_statistical_unit_and_duplicates_are_rejected():
    rows = [{"deal_id": "0", "seat": str(seat), "score": str(score)} for seat, score in enumerate((0, 3, 6))]
    assert deal_means(rows) == {0: 3}
    with pytest.raises(ValueError, match="Duplicate"):
        deal_means(rows + rows[:1])
    with pytest.raises(ValueError, match="Incomplete"):
        deal_means(rows[:2])


def test_selection_does_not_force_a_candidate_and_uses_both_opponents():
    metrics, paired = [], []
    for policy in ("Original", "A", "B", "C"):
        for opponent in ("Random", "Greedy"):
            metrics.append({"policy": policy, "opponent": opponent, "mean_score": 1,
                            "ci_low": -1, "loss_le_100": 0.1})
            if policy != "Original":
                paired.append({"policy": policy, "opponent": opponent, "reference": "Original", "ci_low": 1})
    assert choose_candidate(metrics, paired) is None
    for row in metrics:
        if row["policy"] == "C":
            row["ci_low"] = 0.5
    assert choose_candidate(metrics, paired) == "C"
    next(row for row in paired if row["policy"] == "C" and row["opponent"] == "Random")["ci_low"] = -0.1
    assert choose_candidate(metrics, paired) is None


def test_final_validation_rejects_changed_source_and_unselected_candidate(tmp_path):
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"source_fingerprint": {}, "selected": "C"}))
    with pytest.raises(ValueError, match="sources changed"):
        final_validation(tmp_path, selection)
    selection.write_text(json.dumps({"source_fingerprint": source_fingerprint(), "selected": None}))
    with pytest.raises(ValueError, match="No selected"):
        final_validation(tmp_path, selection)


def test_final_validation_refuses_repeated_official_schedule(tmp_path):
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"source_fingerprint": source_fingerprint(), "selected": "C"}))
    (tmp_path / "official").mkdir()
    with pytest.raises(FileExistsError, match="no repeated"):
        final_validation(tmp_path, selection)
