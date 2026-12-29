import numpy as np
import pandas as pd

from animal_re_id.models import EncounterPredictions, merge_data


def make_dataset(factory, identities):
    return factory(pd.DataFrame({"image_id": ["a", "b"], "path": ["a.jpg", "b.jpg"], "encounter_id": ["first", "second"], "identity": identities}))


def test_masked_candidates_do_not_count_as_matches(wildlife_dataset_factory):
    dataset = make_dataset(wildlife_dataset_factory, ["A", "B"])
    identities = {"first": "A", "second": "B"}
    similarity = np.array([[-np.inf, 0.5], [-np.inf, -np.inf]])

    predictions = EncounterPredictions.classify(similarity, dataset, dataset, "heads", "matcher", k_max=3)

    for result in (predictions, merge_data([predictions])):
        assert result.compute_matches(1, identities) == 0
        assert result.compute_matches(3, identities) == 0
        top = result.get_top_predictions(identities)
        assert top["prediction"].tolist() == ["B", ""]
        assert not top["correct"].any()
        assert (False, -np.inf, "") in result.compute_matches_by_part(1, identities)


def test_negative_scores_cannot_promote_an_ignored_pair(wildlife_dataset_factory):
    dataset = make_dataset(wildlife_dataset_factory, ["A", "B"])
    similarity = np.array([[-np.inf, -0.25], [-0.5, -np.inf]])
    predictions = EncounterPredictions.classify(similarity, dataset, dataset, "heads", "matcher")

    assert predictions.extract_highest_predictions().empty
    result = predictions.extract_highest_predictions(min_similarity=-1)
    assert result["similarity_orig"].tolist() == [-0.25]
    assert result[["image_id1", "image_id2"]].values.tolist() == [["a", "b"]]


def test_non_finite_scores_do_not_hide_a_valid_candidate(wildlife_dataset_factory):
    dataset = make_dataset(wildlife_dataset_factory, ["A", "B"])
    similarity = np.array([[np.nan, 0.5], [0.25, np.inf]])
    predictions = EncounterPredictions.classify(similarity, dataset, dataset, "heads", "matcher", k_max=1)

    assert predictions.compute_matches(1, {"first": "B", "second": "A"}) == 2
    assert np.isnan(similarity[0, 0]) and np.isposinf(similarity[1, 1])
