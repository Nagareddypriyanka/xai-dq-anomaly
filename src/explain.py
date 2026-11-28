"""Steps 5-6: explanation helpers (stability measures, grouping, SHAP / LIME wrappers, correctness, permutation importance, fairness check)."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def global_importance(attributions, feature_names):
    """Mean absolute attribution per feature (from SHAP or LIME), sorted high to low."""
    return pd.Series(np.abs(np.asarray(attributions)).mean(axis=0), index=feature_names).sort_values(ascending=False)


def topk_jaccard(imp_a, imp_b, k=5):
    """Overlap of the top-k features of two importance rankings: 1 = same top-k, 0 = none shared."""
    a, b = set(imp_a.sort_values(ascending=False).index[:k]), set(imp_b.sort_values(ascending=False).index[:k])
    return len(a & b) / len(a | b)


def rank_spearman(imp_a, imp_b):
    """Spearman rank correlation of two importance vectors over the same features: 1 = identical ranking."""
    common = imp_a.dropna().index.intersection(imp_b.dropna().index)
    if imp_a[common].nunique() < 2 or imp_b[common].nunique() < 2:
        return np.nan                                  # undefined when one ranking is all ties
    return spearmanr(imp_a[common], imp_b[common]).statistic


def top_feature_matches(top_feature, issue, expected=None):
    """RQ3 check: does the most important feature for a flagged row point to its injected issue?"""
    expected = expected or EXPECTED_FEATURES
    if issue != 'missing' and top_feature.endswith('_missing'):
        return False
    return any(top_feature.startswith(prefix) for prefix in expected.get(issue, []))


# Which features count as 'pointing to the right cause' for each injected issue
EXPECTED_FEATURES = {
    'missing': ['amount_missing', 'oldbalanceOrg_missing', 'newbalanceOrig_missing', 'category_missing', 'city_missing'],
    'duplicate': ['is_repeat'],
    'balance': ['abs_balance_diff', 'newbalanceOrig'],
    'numerical': ['amount_log', 'amount_negative', 'abs_balance_diff'],
    'categorical': ['type_', 'category_', 'payment_method_'],
    'crossfield': ['city_state_mismatch', 'hour_mismatch', 'state_', 'hour'],
}


# =====================================================================================================
# Step 6 helpers: grouping one-hot columns, SHAP / LIME wrappers, correctness (RQ3), grouped permutation
# importance and false-alarm rates by group (ethics). SHAP and LIME are imported inside the functions,
# so the rest of the project works without them.
# =====================================================================================================

ONEHOT_PARENTS = ['category_risk', 'payment_method', 'device_type', 'device_os', 'category', 'type', 'city', 'state']


def parent_of(feature):
    """Map a feature to its parent column: one-hot dummies ('city_Perth') -> 'city';
    check features ('city_state_mismatch', 'category_invalid', 'city_missing') and numeric fields keep their name."""
    if feature.endswith(('_invalid', '_missing', '_mismatch')):
        return feature
    for p in ONEHOT_PARENTS:                         # longest names first, so 'category_risk_x' -> 'category_risk'
        if feature.startswith(p + '_'):
            return p
    return feature


def group_matrix(values, feature_names):
    """Rows x features attributions -> rows x parent columns, summing ABSOLUTE attributions within each parent.
    Valid for SHAP because attributions are additive."""
    df = pd.DataFrame(np.abs(np.asarray(values)), columns=feature_names)
    return df.T.groupby(parent_of).sum().T


# Parent columns that count as 'pointing to the right cause' for each injected issue (after grouping)
EXPECTED_PARENTS = {
    'missing': ['amount_missing', 'oldbalanceOrg_missing', 'newbalanceOrig_missing', 'category_missing',
                'city_missing', 'amount_log', 'oldbalanceOrg', 'newbalanceOrig', 'category', 'city'],
    'duplicate': ['is_repeat'],
    'balance': ['abs_balance_diff', 'newbalanceOrig'],
    'numerical': ['amount_log', 'amount_negative', 'abs_balance_diff'],
    'categorical': ['type_invalid', 'category_invalid', 'payment_method_invalid', 'type', 'category', 'payment_method'],
    'crossfield': ['city_state_mismatch', 'hour_mismatch', 'city', 'state', 'hour'],
}


def correctness(grouped, issues, k=1):
    """RQ3: share of explained rows whose top-k parent columns include an expected cause of their injected issue."""
    hits = []
    for (_, row), issue in zip(grouped.iterrows(), issues):
        top = row.sort_values(ascending=False).index[:k]
        hits.append(bool(set(top) & set(EXPECTED_PARENTS.get(issue, []))))
    return np.array(hits)


def shap_explain(name, pipe, X_rows):
    """SHAP values for the positive class of a fitted pipeline (imputer -> tree model), on raw feature rows.
    Uses TreeSHAP (exact for tree ensembles). Returns (values n x f, fidelity error): the fidelity error is the
    largest gap between the probability rebuilt from SHAP (base + sum) and the model's own probability."""
    import shap
    model, Xt = pipe[-1], pipe[:-1].transform(X_rows)
    exp = shap.TreeExplainer(model)(Xt)
    vals, base = np.asarray(exp.values), np.asarray(exp.base_values)
    if vals.ndim == 3:                               # (n, features, classes) -> positive class
        vals, base = vals[:, :, 1], base[:, 1]
    rebuilt = base + vals.sum(axis=1)
    prob = pipe.predict_proba(X_rows)[:, 1]
    if name == 'XGBoost':                            # XGBoost explains log-odds: convert back to probability
        rebuilt = 1 / (1 + np.exp(-rebuilt))
    return vals, float(np.max(np.abs(rebuilt - prob)))


def lime_explain(pipe, X_train_sample, X_rows, feature_names, num_samples=1000, num_features=10, seed=42):
    """LIME weights for the positive class (rows x features, 0 for features LIME did not select)
    and the R^2 of each local surrogate model (LIME's own fidelity score)."""
    from lime.lime_tabular import LimeTabularExplainer
    imp = pipe[:-1]
    bg = imp.transform(X_train_sample)
    # 0/1 columns (one-hot and check flags) are declared categorical, so LIME perturbs them by sampling 0 or 1
    # with their training frequencies instead of binning them like continuous values
    binary = [j for j in range(bg.shape[1]) if set(np.unique(bg[:, j])) <= {0, 1}]
    explainer = LimeTabularExplainer(bg, feature_names=list(feature_names), categorical_features=binary,
                                     class_names=['clean', 'error'], mode='classification',
                                     discretize_continuous=True, random_state=seed)
    predict = pipe[-1].predict_proba
    W, scores = np.zeros((len(X_rows), len(feature_names))), []
    for i, row in enumerate(imp.transform(X_rows)):
        e = explainer.explain_instance(row, predict, num_features=num_features, num_samples=num_samples, labels=(1,))
        for j, w in e.as_map()[1]:
            W[i, j] = w
        scores.append(e.score)
    return W, np.array(scores)


def grouped_permutation_importance(score_fn, X, y, n_repeats=3, seed=42):
    """Drop in PR-AUC when all columns of one parent are shuffled together (works for any model).
    score_fn(X) must return anomaly scores (higher = more anomalous)."""
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(seed)
    base = average_precision_score(y, score_fn(X))
    groups = pd.Series(X.columns, index=X.columns).groupby(parent_of).groups
    out = {}
    for parent, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[list(cols)] = X[list(cols)].values[perm]
            drops.append(base - average_precision_score(y, score_fn(Xp)))
        out[parent] = np.mean(drops)
    return pd.Series(out).sort_values(ascending=False)


def false_alarm_by_group(flags, issue, attrs, cols=('city', 'state', 'device_type', 'category')):
    """Ethics check: false-alarm rate (share of CLEAN rows flagged) for each value of each attribute."""
    clean = issue.values == 'none'
    rows = []
    for c in cols:
        s = pd.Series(np.asarray(flags)[clean], index=attrs.index[clean]).groupby(attrs[c].values[clean])
        for value, rate in s.mean().items():
            rows.append({'attribute': c, 'value': value, 'false_alarm_rate': rate, 'clean_rows': int(s.size()[value])})
    return pd.DataFrame(rows)
