import pandas as pd
import pytest

from src.explain import rank_spearman, top_feature_matches, topk_jaccard


def test_jaccard_and_spearman():
    a = pd.Series([5, 4, 3, 2, 1], index=list('abcde'))
    assert topk_jaccard(a, a, k=3) == 1.0
    assert rank_spearman(a, a) == pytest.approx(1.0)
    b = pd.Series([1, 2, 3, 4, 5], index=list('abcde'))
    assert topk_jaccard(a, b, k=2) == 0.0
    assert rank_spearman(a, b) == pytest.approx(-1.0)


def test_top_feature_matches():
    assert top_feature_matches('abs_balance_diff', 'balance')
    assert top_feature_matches('type_invalid', 'categorical')
    assert not top_feature_matches('category_missing', 'categorical')
    assert not top_feature_matches('hour', 'balance')


def test_parent_of_groups_onehot_but_keeps_checks():
    from src.explain import parent_of
    assert parent_of('city_Perth') == 'city'
    assert parent_of('category_risk_high') == 'category_risk'
    assert parent_of('category_Food') == 'category'
    assert parent_of('category_invalid') == 'category_invalid'
    assert parent_of('city_state_mismatch') == 'city_state_mismatch'
    assert parent_of('city_missing') == 'city_missing'
    assert parent_of('amount_log') == 'amount_log'


def test_group_matrix_sums_absolute_values():
    import numpy as np
    from src.explain import group_matrix
    g = group_matrix(np.array([[0.2, -0.3, 0.5]]), ['city_Perth', 'city_Sydney', 'amount_log'])
    assert abs(g.loc[0, 'city'] - 0.5) < 1e-9 and abs(g.loc[0, 'amount_log'] - 0.5) < 1e-9


def test_correctness_top1():
    import pandas as pd
    from src.explain import correctness
    g = pd.DataFrame({'abs_balance_diff': [0.9, 0.1], 'hour': [0.1, 0.8]})
    assert list(correctness(g, ['balance', 'balance'])) == [True, False]


def test_grouped_permutation_importance_finds_the_signal():
    import numpy as np, pandas as pd
    from src.explain import grouped_permutation_importance
    rng = np.random.default_rng(0)
    X = pd.DataFrame({'abs_balance_diff': rng.random(500), 'hour': rng.random(500)})
    y = (X['abs_balance_diff'] > 0.8).astype(int)
    imp = grouped_permutation_importance(lambda Z: Z['abs_balance_diff'].values, X, y)
    assert imp.index[0] == 'abs_balance_diff' and imp['hour'] == 0


def test_baseline_row_uses_mode_for_onehot():
    import pandas as pd
    from src.explain import baseline_row
    X = pd.DataFrame({'city_A': [1, 1, 0], 'city_B': [0, 0, 1], 'amount_log': [1.0, 2.0, 9.0]})
    b = baseline_row(X)
    assert b['city_A'] == 1 and b['city_B'] == 0 and b['amount_log'] == 2.0


def test_occlusion_finds_the_driving_group():
    import numpy as np, pandas as pd
    from src.explain import occlusion_explain, baseline_row
    X = pd.DataFrame({'abs_balance_diff': [0.0, 500.0], 'hour': [3.0, 4.0]})
    occ = occlusion_explain(lambda Z: Z['abs_balance_diff'].values, X, baseline_row(X))
    assert occ.loc[1].idxmax() == 'abs_balance_diff' and occ.loc[1, 'hour'] == 0


def test_rules_score_counts_fired_checks():
    import pandas as pd
    from src.explain import rules_score, CHECK_FAMILIES
    cols = [c for f in CHECK_FAMILIES.values() for c in f]
    X = pd.DataFrame(0, index=range(2), columns=cols)
    X = X.astype(float)
    X.loc[0, 'abs_balance_diff'] = 1e-9                      # rounding noise on a clean row: must not fire
    X.loc[1, ['is_repeat', 'abs_balance_diff']] = [1, 250.0]
    assert list(rules_score(X)) == [0, 2]


def test_remediation_card_text():
    from src.explain import remediation_card
    assert 'deduplicate' in remediation_card(7, 'is_repeat')
