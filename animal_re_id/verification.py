from collections import defaultdict

import networkx as nx
import numpy as np
import pandas as pd

ANSWER_SAME = "same"
ANSWER_DIFFERENT = "different"
PREDICTION_CONFLICT = "conflict"
PREDICTION_NEW = "new"
PREDICTION_UNKNOWN = None


def _with_answers(verification: pd.DataFrame, decisions: list[str]) -> pd.DataFrame:
    answers = verification.copy()
    answers["time"] = 0.0
    answers["answer"] = pd.Series(decisions, index=answers.index, dtype=str)
    return answers


def generate_answers(verification: pd.DataFrame, true_identities: dict) -> pd.DataFrame:
    decisions = [""] * len(verification)
    identified = set()
    rejected = defaultdict(set)
    for i, (encounter, candidate) in enumerate(zip(verification["encounter1"], verification["identity2"])):
        if pd.isna(encounter) or encounter in identified:
            continue
        identity = true_identities[encounter]
        if pd.notna(candidate) and candidate == identity:
            decisions[i] = ANSWER_SAME
            identified.add(encounter)
            continue

        # Image Comparator skips rejected identities, keeping unknown encounters distinct.
        if pd.notna(candidate) and candidate != "unknown":
            key = ("identity", candidate)
        elif "encounter2" in verification and pd.notna(verification["encounter2"].iat[i]):
            key = ("encounter", verification["encounter2"].iat[i])
        else:
            key = ("row", i)
        if key not in rejected[encounter]:
            decisions[i] = ANSWER_DIFFERENT
            rejected[encounter].add(key)
    return _with_answers(verification, decisions)


def generate_answers_discovery(verification: pd.DataFrame, true_identities: dict) -> pd.DataFrame:
    if verification["encounter1"].hasnans or verification["encounter2"].hasnans:
        raise ValueError("Discovery requires both encounters for every pair.")
    decisions = [""] * len(verification)
    groups = nx.utils.UnionFind()
    different = defaultdict(set)
    for i, (encounter1, encounter2) in enumerate(zip(verification["encounter1"], verification["encounter2"])):
        a, b = groups[encounter1], groups[encounter2]
        if a == b or b in different[a]:
            continue

        if true_identities[encounter1] != true_identities[encounter2]:
            decisions[i] = ANSWER_DIFFERENT
            different[a].add(b)
            different[b].add(a)
            continue

        # Transfer the known differences to the representative of the merged group.
        decisions[i] = ANSWER_SAME
        groups.union(a, b)
        if groups[a] == b:
            a, b = b, a
        for other in different.pop(b, set()):
            different[other].remove(b)
            different[other].add(a)
            different[a].add(other)

    return _with_answers(verification, decisions)


def generate_answers_errors(verification: pd.DataFrame, true_identities: dict) -> pd.DataFrame:
    answers = verification.copy()
    answers["time"] = 0.0
    is_same = answers["image_id1"].map(true_identities) == answers["image_id2"].map(true_identities)
    answers["answer"] = np.where(is_same, ANSWER_SAME, ANSWER_DIFFERENT)
    return answers


def answers_to_errors(answers: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    paths = metadata.set_index("image_id")["path"]
    same = answers[answers["answer"] == ANSWER_SAME]

    rows = []
    for _, row in same.iterrows():
        identity1 = row["identity1"]
        identity2 = row["identity2"]
        path1 = paths[row["image_id1"]]
        path2 = paths[row["image_id2"]]
        if identity1 > identity2:
            identity1, identity2 = identity2, identity1
            path1, path2 = path2, path1
        rows.append({"identity1": identity1, "identity2": identity2, "path1": path1, "path2": path2})

    columns = ["identity1", "identity2", "path1", "path2"]
    errors = pd.DataFrame(rows, columns=columns)
    errors = errors.drop_duplicates()
    errors = errors.sort_values(columns, ignore_index=True)
    return errors


def _all_candidates_different(answers: pd.DataFrame, col_identity: str) -> bool:
    different = answers["answer"].eq(ANSWER_DIFFERENT).fillna(False)
    if different.all():
        return True

    # Image Comparator skips further pairs with the same rejected candidate.
    identity = answers[col_identity]
    unknown = identity.isna() | (identity == "unknown")
    decided = different | identity.isin(identity[different & ~unknown])
    if "encounter2" in answers:
        # Each unknown database encounter is a separate candidate.
        encounter = answers["encounter2"]
        decided |= unknown & encounter.isin(encounter[different & unknown].dropna())
    return bool(decided.all())


def answers_to_predictions(answers: pd.DataFrame, col_encounter: str = "encounter1", col_identity: str = "identity2") -> pd.DataFrame:
    rows = []
    for encounter, answers_encounter in answers.groupby(col_encounter, sort=False):
        is_same = answers_encounter["answer"] == ANSWER_SAME
        identities_same = answers_encounter.loc[is_same, col_identity].unique()
        if len(identities_same) == 1:
            prediction = identities_same[0]
        elif len(identities_same) > 1:
            prediction = PREDICTION_CONFLICT
        elif _all_candidates_different(answers_encounter, col_identity):
            prediction = PREDICTION_NEW
        else:
            prediction = PREDICTION_UNKNOWN
        rows.append({"encounter": encounter, "prediction": prediction})
    return pd.DataFrame(rows)


def answers_to_groups(answers: pd.DataFrame, encounters: list | None = None, col_encounter1: str = "encounter1", col_encounter2: str = "encounter2") -> pd.DataFrame:
    graph = nx.Graph()
    if encounters is not None:
        graph.add_nodes_from(encounters)
    graph.add_nodes_from(answers[col_encounter1])
    graph.add_nodes_from(answers[col_encounter2])
    is_same = answers["answer"] == ANSWER_SAME
    graph.add_edges_from(answers.loc[is_same, [col_encounter1, col_encounter2]].to_numpy().tolist())

    rows = []
    for encounters_group in nx.connected_components(graph):
        rows.append({"encounters": sorted(encounters_group)})
    groups = pd.DataFrame(rows, columns=["encounters"])
    groups = groups.sort_values("encounters", key=lambda s: s.str[0], ignore_index=True)
    return groups
