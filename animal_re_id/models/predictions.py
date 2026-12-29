from copy import deepcopy

import numpy as np
import pandas as pd
from wildlife_datasets.datasets import WildlifeDataset
from wildlife_tools.inference import TopkClassifier

DEF_VALUES = [-np.inf, "", "", "", -1, -1]


class EncounterPredictions:
    def __init__(
        self,
        query: WildlifeDataset,
        database: WildlifeDataset,
        scores: dict,
        predictions: dict,
        matching_parts: str | dict,
        matchers: str | dict,
        database_iloc: dict,
        query_iloc: dict,
        k_max: int,
    ) -> None:
        self.query = query
        self.database = database
        self.scores = scores
        self.predictions = predictions
        self.database_iloc = database_iloc
        self.query_iloc = query_iloc
        self.k_max = k_max

        self.matching_parts = self._resolve_tag(matching_parts)
        self.matchers = self._resolve_tag(matchers)
        self._extend_data(k_max)

    @classmethod
    def classify(
        cls,
        similarity: np.ndarray,
        query: WildlifeDataset,
        database: WildlifeDataset,
        matching_part: str,
        matcher: str,
        k_max: int | None = None,
        encounter_col: str = "encounter_id",
        identity_col: str = "identity",
    ) -> "EncounterPredictions":
        encounter_groups = query.metadata.groupby(encounter_col).indices
        encounter_ids = list(encounter_groups.keys())
        identities_database = database.metadata[identity_col].to_numpy()

        similarity_by_encounter, query_iloc_by_encounter = [], []
        for row_idx in encounter_groups.values():
            sub = similarity[row_idx]
            if np.issubdtype(sub.dtype, np.floating):
                sub[~np.isfinite(sub)] = -np.inf
            argmax = sub.argmax(axis=0)
            similarity_by_encounter.append(sub[argmax, np.arange(sub.shape[1])])
            query_iloc_by_encounter.append(row_idx[argmax])
        similarity_by_encounter = np.vstack(similarity_by_encounter)
        query_iloc_by_encounter = np.vstack(query_iloc_by_encounter)

        if k_max is None:
            k_max = len(database)
        classifier = TopkClassifier(identities_database, k=k_max, return_all=True)
        predictions, scores, database_iloc = classifier(similarity_by_encounter)
        scores = scores.astype(np.float64)
        scores_dict = dict(zip(encounter_ids, scores))
        predictions_dict = dict(zip(encounter_ids, predictions))
        database_iloc_dict = dict(zip(encounter_ids, database_iloc))
        query_iloc_dict = {encounter_id: query_iloc_by_encounter[i][database_iloc[i]] for i, encounter_id in enumerate(encounter_ids)}
        return cls(query, database, scores_dict, predictions_dict, matching_part, matcher, database_iloc_dict, query_iloc_dict, k_max)

    def _extend_data(self, k_max: int) -> None:
        data = [self.scores, self.predictions, self.matching_parts, self.matchers, self.database_iloc, self.query_iloc]
        for var, fill_value in zip(data, DEF_VALUES):
            for encounter, value in var.items():
                var[encounter] = array_extend(value, k_max, fill_value)

    def _resolve_tag(self, tag: str | dict) -> dict:
        if isinstance(tag, str):
            return {encounter: np.full(len(score), tag) for encounter, score in self.scores.items()}
        elif isinstance(tag, dict):
            return tag
        else:
            raise ValueError("tag must be str or dict")

    def compute_matches(self, k: int, identities: dict[str, str]) -> int:
        # A masked pair can still be returned by TopkClassifier when fewer than k identities were scored.
        if k == 1:
            return np.sum([np.isfinite(self.scores[encounter][0]) and identities[encounter] == pred[0] for encounter, pred in self.predictions.items()])
        return np.sum([identities[encounter] in pred[:k][np.isfinite(self.scores[encounter][:k])] for encounter, pred in self.predictions.items()])

    def compute_matches_by_part(self, k: int, identities: dict[str, str]) -> list[tuple]:
        if k == 1:
            results = []
            for encounter, pred in self.predictions.items():
                score = self.scores[encounter][0]
                valid = np.isfinite(score)
                success = valid and identities[encounter] == pred[0]
                matching_part = self.matching_parts[encounter][0] if valid else ""
                results.append((success, score, matching_part))
        else:
            raise NotImplementedError("Not yet implemented")
        return results

    def get_top_predictions(self, true_identities: dict[str, str] | None = None) -> pd.DataFrame:
        encounters = sorted(self.predictions)
        results = pd.DataFrame(
            {
                "encounter": encounters,
                "prediction": [self.predictions[encounter][0] for encounter in encounters],
                "matching_part": [self.matching_parts[encounter][0] for encounter in encounters],
                "similarity_score": [self.scores[encounter][0] for encounter in encounters],
            }
        )
        valid = np.isfinite(results["similarity_score"])
        results["prediction"] = results["prediction"].where(valid, "")
        results["matching_part"] = results["matching_part"].where(valid, "")
        if true_identities is not None:
            results.insert(1, "true_identity", [true_identities[encounter] for encounter in encounters])
            results["in_database"] = results["true_identity"].isin(set(self.database.metadata["identity"]))
            results["correct"] = valid & (results["true_identity"] == results["prediction"])
        return results

    def extract_highest_predictions(
        self,
        *,
        sort_by: str = "similarity",
        min_similarity: float = 0,
        max_per_identity: int | None = None,
        unlimited_unknown: bool = True,
        max_per_encounter: int | None = None,
        max_matches: int | None = None,
    ) -> pd.DataFrame:
        # Flatten scores/predictions/matching_parts/matchers/database_iloc/query_iloc (dict[encounter -> array])
        # into one row per (encounter, candidate identity).
        encounters, scores, identities2, matching_part, matcher, database_iloc, query_iloc = [], [], [], [], [], [], []
        for encounter in self.scores:
            n = len(self.scores[encounter])
            encounters.extend([encounter] * n)
            scores.extend(self.scores[encounter])
            identities2.extend(self.predictions[encounter])
            matching_part.extend(self.matching_parts[encounter])
            matcher.extend(self.matchers[encounter])
            database_iloc.extend(self.database_iloc[encounter])
            query_iloc.extend(self.query_iloc[encounter])

        results = pd.DataFrame(
            {
                "encounter1": encounters,
                "identity2": identities2,
                "matching_part": matching_part,
                "matcher": matcher,
                "similarity_orig": scores,
                "database_iloc": database_iloc,
                "query_iloc": query_iloc,
            }
        )

        # Normalize similarity per (matching_part, matcher) (matching the old gather_df convention).
        # A negative divisor would reverse the ranking and turn masked scores into +inf.
        maxima = results.groupby(["matching_part", "matcher"])["similarity_orig"].transform("max")
        results["similarity"] = results["similarity_orig"] / maxima.where(maxima > 0, 1)

        # Recover integer identity columns once the blank padding has been filtered out.
        results = results[results["similarity"] > min_similarity].infer_objects()
        results = results.sort_values([sort_by, "encounter1", "identity2"], ascending=[False, True, True], kind="stable").reset_index(drop=True)

        results["identity1"] = self.query.metadata["identity"].to_numpy()[results["query_iloc"]]
        results["encounter2"] = self.database.metadata["encounter_id"].to_numpy()[results["database_iloc"]]
        results["image_id1"] = self.query.metadata["image_id"].to_numpy()[results["query_iloc"]]
        results["image_id2"] = self.database.metadata["image_id"].to_numpy()[results["database_iloc"]]

        # Keep only one match between unique images (the two directions of a pair now collide)
        results["image_lo"], results["image_hi"] = _pair_codes(results[["image_id1", "image_id2"]])
        results = results.drop_duplicates(subset=["image_lo", "image_hi", "matching_part"]).reset_index(drop=True)

        # Keep only at most max_per_identity matches per a pair of identities (unordered)
        if max_per_identity is not None:
            pairs = results[["identity1", "identity2"]]
            if unlimited_unknown:
                pairs = pairs[~pairs.eq("unknown").any(axis=1)]
            lo, hi = _pair_codes(pairs)
            kept = pairs.groupby([lo, hi], sort=False).head(max_per_identity)
            results = results.drop(index=pairs.index.difference(kept.index))

        # Keep only at most max_per_encounter matches per query encounter
        if max_per_encounter is not None:
            results = results.groupby("encounter1", sort=False).head(max_per_encounter)

        # Keep only at most max_matches matches overall
        if max_matches is not None:
            results = results.iloc[:max_matches]

        # When the query is compared with itself, order each pair so that encounter1 < encounter2
        if self.query.metadata.equals(self.database.metadata):
            swap = results["encounter1"] > results["encounter2"]
            for col1, col2 in [("encounter1", "encounter2"), ("identity1", "identity2"), ("image_id1", "image_id2")]:
                results.loc[swap, [col1, col2]] = results.loc[swap, [col2, col1]].to_numpy()

        columns = [
            "encounter1",
            "encounter2",
            "identity1",
            "identity2",
            "image_id1",
            "image_id2",
            "matching_part",
            "matcher",
            "similarity",
            "similarity_orig",
        ]
        return results[columns].reset_index(drop=True)


def _pair_codes(pairs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    # Use the same codes for both columns. IDs can contain underscores, and an
    # unknown query can be paired with an integer database identity.
    codes, _ = pd.factorize(pairs.to_numpy(dtype=object).ravel())
    a, b = codes.reshape(-1, 2).T
    return np.minimum(a, b), np.maximum(a, b)


def _padding(n: int, fill_value: float | int | str) -> np.ndarray:
    # Blank slots must coexist with integer identities without converting them to strings.
    return np.full(n, fill_value, dtype=object if isinstance(fill_value, str) else None)


def array_extend(x: np.ndarray, n: int, fill_value: float | int | str) -> np.ndarray:
    n_missing = n - len(x)
    if n_missing > 0:
        return np.concatenate((x, _padding(n_missing, fill_value)))
    return x


def _offset_iloc(iloc_dict: dict, offset: int) -> dict:
    if offset == 0:
        return iloc_dict
    return {encounter: np.where(value == -1, -1, value + offset) for encounter, value in iloc_dict.items()}


def _merge_wildlife_datasets(datasets: list[WildlifeDataset]) -> WildlifeDataset:
    first = datasets[0]
    for dataset in datasets:
        if dataset.root != first.root or dataset.img_load != first.img_load:
            raise ValueError("All EncounterPredictions must share the same dataset root and img_load to be merged")

    merged = deepcopy(first)
    merged.df = pd.concat([dataset.metadata for dataset in datasets], ignore_index=True)
    return merged


def merge_data(data: list[EncounterPredictions]) -> EncounterPredictions:
    k_max = data[0].k_max
    for d in data:
        if d.k_max != k_max:
            raise ValueError(f"All EncounterPredictions must already be padded/truncated to k_max={k_max}, got {d.k_max}")

    # Different matching_parts use disjoint row subsets of the underlying dataset (see
    # MatchingDataset.for_matching_part), so query/database - and the iloc positions recorded
    # against them - can legitimately differ between instances. When they do, combine them into
    # one dataset and shift each instance's ilocs into that combined dataset's index space.
    same_query = all(d.query.metadata.equals(data[0].query.metadata) for d in data)
    if same_query:
        merged_query = data[0].query
        query_offsets = [0] * len(data)
    else:
        merged_query = _merge_wildlife_datasets([d.query for d in data])
        query_offsets = np.cumsum([0] + [len(d.query.metadata) for d in data])[:-1]

    same_database = all(d.database.metadata.equals(data[0].database.metadata) for d in data)
    if same_database:
        merged_database = data[0].database
        database_offsets = [0] * len(data)
    else:
        merged_database = _merge_wildlife_datasets([d.database for d in data])
        database_offsets = np.cumsum([0] + [len(d.database.metadata) for d in data])[:-1]

    # Each instance already carries its own source label per encounter via .matching_parts/.matchers
    # (set by classify()), so both are merged the same way as scores/predictions/etc below.
    scores = [d.scores for d in data]
    predictions = [d.predictions for d in data]
    matching_parts = [d.matching_parts for d in data]
    matchers = [d.matchers for d in data]
    database_iloc = [_offset_iloc(d.database_iloc, database_offsets[i]) for i, d in enumerate(data)]
    query_iloc = [_offset_iloc(d.query_iloc, query_offsets[i]) for i, d in enumerate(data)]
    encounters = set().union(*scores)

    # For each encounter, combine candidates from every source, then sort/dedupe/truncate to k_max
    fields = [scores, predictions, matching_parts, matchers, database_iloc, query_iloc]
    merged = [{} for _ in fields]
    for encounter in encounters:
        arrays = [np.concatenate([source[encounter] if encounter in source else _padding(k_max, fill_value) for source in field]) for field, fill_value in zip(fields, DEF_VALUES)]

        # Sort the values starting with highest scores
        idx = np.argsort(arrays[0])[::-1]
        arrays = [a[idx] for a in arrays]

        # Keep only unique predictions
        labels = arrays[1]
        if labels.dtype == object:
            # Sort mixed integer labels and blank slots before finding their first occurrences.
            labels, _ = pd.factorize(labels, sort=True)
        _, idx = np.unique(labels, return_index=True)
        arrays = [a[idx] for a in arrays]

        # Sort again by score, since np.unique reorders by value rather than by score
        idx = np.argsort(arrays[0])[::-1]
        arrays = [a[idx] for a in arrays]

        # Extract the highest scores
        for merged_field, array, fill_value in zip(merged, arrays, DEF_VALUES):
            merged_field[encounter] = array_extend(array, k_max, fill_value)[:k_max]
    scores_merged, predictions_merged, matching_parts_merged, matchers_merged, database_iloc_merged, query_iloc_merged = merged

    return EncounterPredictions(
        merged_query,
        merged_database,
        scores_merged,
        predictions_merged,
        matching_parts_merged,
        matchers_merged,
        database_iloc_merged,
        query_iloc_merged,
        k_max,
    )
