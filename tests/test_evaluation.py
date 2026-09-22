import pytest

from evaluation import compute_answer_metrics, extract_answer


@pytest.mark.parametrize("prediction,rank1,beam", [
    (["# Answer: London", "# Answer: Paris"], 0, 1),
    (["malformed", "# Answer: Paris"], 0, 1),
    (["# Answer: Paris", "# Answer: Paris"], 1, 1),
    ("# Reasoning Path: Paris -> country -> France\n# Answer: France", 0, 0),
    ("# Answer:\nParis", 1, 1),
    ("<PATH>France -> capital -> Paris</PATH>", 0, 0),
    ([], 0, 0),
    ("", 0, 0),
])
def test_rank_and_beam_are_distinct(prediction, rank1, beam):
    result = compute_answer_metrics([{"prediction": prediction, "ground_truth": ["Paris"]}])
    assert result["rank1_answer_hits"] == rank1
    assert result["beam_answer_hits"] == beam


def test_path_only_v2_scores_terminal_not_intermediate_entity():
    prediction = "<PATH>Paris -> country -> France</PATH>"
    assert extract_answer(prediction, "DCA_v2_Dynamic") == "France"
    result = compute_answer_metrics([
        {"prediction": prediction, "mode": "DCA_v2_NoGates", "ground_truth": ["Paris"]},
        {"prediction": prediction, "mode": "DCA_v2_NoGates", "ground_truth": ["France"]},
    ])
    assert result["rank1_answer_hit_pct"] == 50.0


def test_empty_outputs_and_missing_gold_stay_in_denominator():
    result = compute_answer_metrics([
        {"prediction": "# Answer: Paris", "ground_truth": ["Paris"]},
        {"prediction": "", "ground_truth": ["Paris"]},
        {"prediction": "# Answer: Paris", "ground_truth": [""]},
        {"prediction": "# Answer: Paris", "ground_truth": []},
    ])
    assert result["rank1_answer_hit_pct"] == 25.0
    assert result["beam_answer_hit_pct"] == 25.0
    assert result["n_missing_gold"] == 2
    assert result["n_missing_rank1_answer"] == 1
    assert compute_answer_metrics([])["rank1_answer_hit_pct"] == 0.0


def test_inline_answer_marker_and_multiple_gold_answers():
    result = compute_answer_metrics([{
        "prediction": "<PATH>France -> capital -> Paris</PATH> # Answer: Paris",
        "ground_truth": ["Lyon", "Paris"],
    }])
    assert result["rank1_answer_hits"] == 1
