"""
Leak tests: prove no ML tool sees data from on or after its as_of date.

    python -m pytest ml/tests -q        (or: python -m ml.tests.test_no_leak)
"""
import pandas as pd

from ml.treatment.score import vindication_score
from ml.votes.features import build, load_tables


def test_history_features_only_use_earlier_decisions():
    _, votes, utts = load_tables()
    df = build(votes, utts)
    used = df["hist_max_decided"].notna()
    assert (df.loc[used, "hist_max_decided"] < df.loc[used, "argued"]).all()


def test_case_never_sees_its_own_outcome():
    """Change one case's votes; its own features must not move."""
    _, votes, utts = load_tables()
    cid = votes[votes["year"] == 2015]["case_id"].iloc[0]
    target = votes[votes["case_id"] == cid]
    before = build(votes, utts, targets=target).set_index("judge").sort_index()
    flipped = votes.copy()
    flipped.loc[flipped["case_id"] == cid, "y"] = 1 - flipped.loc[flipped["case_id"] == cid, "y"]
    after = build(flipped, utts, targets=target).set_index("judge").sort_index()
    cols = ["j_pet_rate", "j_pet_rate_2y", "court_pet_rate", "court_pet_rate_2y"]
    pd.testing.assert_frame_equal(before[cols], after[cols])


def test_future_votes_change_nothing():
    """Delete every vote decided after a case's argument; its features must not move."""
    _, votes, utts = load_tables()
    cid = votes[votes["year"] == 2010]["case_id"].iloc[0]
    target = votes[votes["case_id"] == cid]
    as_of = target["argued"].iloc[0]
    full = build(votes, utts, targets=target).set_index("judge").sort_index()
    past_only = build(votes[votes["decided"] < as_of], utts, targets=target).set_index("judge").sort_index()
    cols = ["j_pet_rate", "j_pet_rate_2y", "j_dissent_rate", "court_pet_rate"]
    pd.testing.assert_frame_equal(full[cols], past_only[cols])


def test_vindication_score_bounds():
    assert vindication_score([]) == 0
    assert vindication_score([("adopted", 1.0)]) == 1.0
    assert vindication_score([("cited", 1.0)] * 50) < vindication_score([("adopted", 1.0)])
    assert vindication_score([("relied_on", 1), ("cited_to_reject", 1)]) < vindication_score([("relied_on", 1)])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
