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


def test_numeric_identities_survive_padding_and_merging(wildlife_dataset_factory):
    dataset = make_dataset(wildlife_dataset_factory, [10, 20])
    identities = {"first": 10, "second": 20}
    predictions = EncounterPredictions.classify(np.eye(2), dataset, dataset, "heads", "matcher", k_max=10)

    for result in (predictions, merge_data([predictions])):
        assert result.compute_matches(1, identities) == 2
        assert result.compute_matches(10, identities) == 2
        assert result.get_top_predictions(identities)["correct"].all()
        assert result.extract_highest_predictions(max_per_identity=1)["identity2"].tolist() == [10, 20]


def test_numeric_labels_when_one_part_is_missing(wildlife_dataset_factory):
    query = make_dataset(wildlife_dataset_factory, ["unknown", "unknown"])
    database = make_dataset(wildlife_dataset_factory, [10, 20])
    first = query.get_subset([0])
    second = query.get_subset([1])

    heads = EncounterPredictions.classify(np.array([[0.75, 0.25]]), first, database, "heads", "matcher", k_max=1)
    flippers = EncounterPredictions.classify(np.array([[0.5, 0.25]]), second, database, "flippers", "matcher", k_max=1)
    result = merge_data([heads, flippers])

    assert result.compute_matches(1, {"first": 10, "second": 10}) == 2
    assert result.extract_highest_predictions(max_per_identity=1)["identity2"].tolist() == [10, 10]
    assert result.extract_highest_predictions(max_per_identity=1, unlimited_unknown=False)["identity2"].tolist() == [10]


def test_image_pairs_with_underscores_stay_distinct(wildlife_dataset_factory):
    query = make_dataset(wildlife_dataset_factory, ["A", "B"])
    database = make_dataset(wildlife_dataset_factory, ["C", "D"])
    query.df["image_id"] = ["animal_001_crop", "animal_001"]
    database.df["image_id"] = ["turtle_002", "crop_turtle_002"]
    predictions = EncounterPredictions.classify(np.eye(2), query, database, "heads", "matcher")

    assert len(predictions.extract_highest_predictions()) == 2
