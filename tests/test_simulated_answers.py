import pandas as pd
import pytest

from animal_re_id.verification import answers_to_groups, answers_to_predictions, generate_answers, generate_answers_discovery


def test_identification_with_interleaved_encounters_and_repeated_index():
    pairs = pd.DataFrame({"encounter1": ["A", "B", "A", "B", "A"], "identity2": ["x", "y", "x", "z", "z"]}, index=[0, 0, 1, 1, 2])
    answers = generate_answers(pairs, {"A": "z", "B": "y"})

    assert answers.index.equals(pairs.index)
    assert answers["answer"].tolist() == ["different", "same", "", "", "same"]
    assert answers_to_predictions(answers)["prediction"].tolist() == ["z", "y"]


def test_rejected_unknowns_are_distinct_by_encounter():
    pairs = pd.DataFrame({"encounter1": ["A"] * 5, "encounter2": [1, 2, 1, 3, 4], "identity2": ["unknown", "unknown", "unknown", "x", "x"]})
    answers = generate_answers(pairs, {"A": "y"})

    assert answers["answer"].tolist() == ["different", "different", "", "different", ""]
    assert answers_to_predictions(answers)["prediction"].tolist() == ["new"]


def test_discovery_tracks_differences_when_groups_merge():
    # A and C are different. Merge A with B and C with D, then ask in reverse order.
    pairs = pd.DataFrame({"encounter1": ["A", "B", "C", "D", "A", "B"], "encounter2": ["C", "A", "D", "B", "B", "C"]})
    answers = generate_answers_discovery(pairs, {"A": 1, "B": 1, "C": 2, "D": 2})

    assert answers["answer"].tolist() == ["different", "same", "same", "", "", ""]
    assert answers_to_groups(answers)["encounters"].tolist() == [["A", "B"], ["C", "D"]]


def test_discovery_keeps_pairs_with_repeated_index_separate():
    pairs = pd.DataFrame({"encounter1": ["A", "B", "A"], "encounter2": ["B", "C", "C"]}, index=[0, 0, 1])
    answers = generate_answers_discovery(pairs, {"A": 1, "B": 1, "C": 2})

    assert answers.index.equals(pairs.index)
    assert answers["answer"].tolist() == ["same", "different", ""]
    assert answers_to_groups(answers)["encounters"].tolist() == [["A", "B"], ["C"]]


def test_empty_discovery():
    pairs = pd.DataFrame(columns=["encounter1", "encounter2"])
    answers = generate_answers_discovery(pairs, {})
    assert answers_to_groups(answers)["encounters"].empty


def test_discovery_missing_encounter():
    pairs = pd.DataFrame({"encounter1": ["A"], "encounter2": [None]})
    with pytest.raises(ValueError, match="both encounters"):
        generate_answers_discovery(pairs, {"A": 1})
