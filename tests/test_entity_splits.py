from local_forecast.indexing import assert_entity_disjoint, make_entity_folds


def test_entity_splits_are_disjoint_and_complete(panel):
    folds = make_entity_folds(panel, "entity_id", 3, stratify_cols=("group",), seed=7)
    assert folds["entity_id"].nunique() == panel["entity_id"].nunique()
    for fold in range(3):
        valid = folds.loc[folds["fold"] == fold, "entity_id"]
        train = folds.loc[folds["fold"] != fold, "entity_id"]
        assert len(valid) > 0
        assert_entity_disjoint(train, valid)

