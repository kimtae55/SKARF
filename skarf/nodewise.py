"""Node-wise weighted survival forest using scikit-survival log-rank splits.

Scores are nonnegative sampling weights, fixed within each tree. A callback
receives only that tree's bootstrap rows (including duplicates). Set epsilon=0
for an unblended callback prior; the default blends in 3% uniform probability.
Tree fitting uses unique in-bag rows with multiplicity weights, so sample-size
constraints count distinct patients as in native RSF.
Constant columns within each node are skipped without consuming mtry. If fewer
than mtry nonconstant columns have positive weight, all such columns are used without
filling from zero-probability columns. All-zero scores imply uniform
sampling. Scores may be name-keyed mappings (missing names have weight zero)
or vectors in column order.

The eligibility-aware weighted proposal draws mtry eligible nonconstant
positive-weight candidates for every prior, including uniform controls. This
is a proposal improvement, not bitwise native-RSF candidate-budget semantics:
native search ensures a nonconstant draw, but discovered constants can count
toward max_features. Eligibility does not require a valid leaf-size partition;
we do not refill candidates when their library split search fails.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from sksurv.nonparametric import kaplan_meier_estimator, nelson_aalen_estimator
from sksurv.tree import SurvivalTree
from sksurv.util import Surv


@dataclass
class _Node:
    feature: int = -1
    threshold: float = 0.0
    left: object = None
    right: object = None
    survival: object = None
    chf: object = None


@dataclass
class _Tree:
    root: _Node
    bootstrap_indices: np.ndarray
    proposal: np.ndarray
    candidate_samples: list


def _step_values(times, values, grid, initial):
    indices = np.searchsorted(times, grid, side="right") - 1
    return np.where(indices >= 0, values[np.maximum(indices, 0)], initial)


def _cache_stump_curves(node, stump, index, grid):
    # SurvivalTree's prediction methods use channel 0 for NA and 1 for KM.
    # Projection creates owned arrays, so leaves do not retain the stump tree.
    values = stump.tree_.value[index]
    node.chf = _step_values(stump.unique_times_, values[:, 0], grid, 0.0)
    node.survival = _step_values(stump.unique_times_, values[:, 1], grid, 1.0)


def _proposal(scores, names, epsilon):
    n_features = len(names)
    if scores is None:
        return np.full(n_features, 1.0 / n_features)
    if isinstance(scores, Mapping):
        scores = [scores.get(name, 0.0) for name in names]
    weights = np.asarray(scores, dtype=float)
    if weights.shape != (n_features,) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("feature scores must be finite nonnegative weights, one per column")
    maximum = weights.max()
    if maximum == 0:
        return np.full(n_features, 1.0 / n_features)
    weights = weights / maximum
    return (1 - epsilon) * weights / weights.sum() + epsilon / n_features


def _sample_candidates(rng, proposal, count, x, rows):
    """Draw up to count eligible columns, weighted without replacement.

    x is the fitted float32 matrix. Constancy uses double differences with a
    1e-7 tolerance; only drawn columns' values are inspected.
    """
    weights = proposal.copy()
    remaining = np.count_nonzero(weights)
    selected = []
    while len(selected) < count and remaining:
        # Filtering a weighted draw order preserves relative proposal weights
        # among eligible columns, without scanning every column's node values.
        drawn = rng.choice(
            len(weights), size=min(count - len(selected), remaining),
            replace=False, p=weights / weights.sum(),
        )
        weights[drawn] = 0
        remaining -= len(drawn)
        values = x[np.ix_(rows, drawn)]
        spans = values.max(axis=0).astype(np.float64) - values.min(axis=0).astype(np.float64)
        selected.extend(drawn[spans > 1e-7])
    # Preserve original column order for sksurv's feature tie-breaking.
    return np.sort(np.asarray(selected, dtype=np.intp))


def _goes_left(x, rows, node):
    # sksurv compares float32 predictors to a double threshold. Avoid NumPy
    # rounding the threshold down to float32 during scalar-array comparison.
    return x[rows, node.feature].astype(np.float64) <= node.threshold


class NodewiseForest:
    """Fitted forest. Curve predictions are arrays on unique_times_ by default.

    Explicit times may be any finite nonnegative vector, including times beyond
    training follow-up; curves then retain their final estimated value.
    """

    def __init__(self, trees, unique_times, event_times, names):
        self.trees_ = trees
        self.unique_times_ = unique_times
        self.event_times_ = event_times
        self.feature_names_in_ = np.asarray(names, dtype=object)
        self.n_features_in_ = len(names)

    def _predict_curves(self, x, attribute, times, initial):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_ or not np.isfinite(x).all():
            raise ValueError("x must be a finite matrix with the fitted number of columns")
        result = np.zeros((len(x), len(self.unique_times_)))
        for tree in self.trees_:
            stack = [(tree.root, np.arange(len(x)))]
            while stack:
                node, rows = stack.pop()
                if node.feature < 0:
                    result[rows] += getattr(node, attribute)
                else:
                    goes_left = _goes_left(x, rows, node)
                    stack.append((node.left, rows[goes_left]))
                    stack.append((node.right, rows[~goes_left]))
        result /= len(self.trees_)
        if times is None:
            return result
        times = np.asarray(times, dtype=float)
        if times.ndim != 1 or not np.isfinite(times).all() or (times < 0).any():
            raise ValueError("times must be a finite nonnegative vector")
        indices = np.searchsorted(self.unique_times_, times, side="right") - 1
        return np.where(indices[None, :] >= 0, result[:, np.maximum(indices, 0)], initial)

    def predict_survival(self, x, times=None):
        """Average leaf Kaplan-Meier survival; shape (n_samples, n_times)."""
        return self._predict_curves(x, "survival", times, 1.0)

    def predict_cumulative_hazard(self, x, times=None):
        """Average leaf Nelson-Aalen cumulative hazard."""
        return self._predict_curves(x, "chf", times, 0.0)

    def predict_risk(self, x):
        """Sum the averaged CHF over the original training event-time grid."""
        return self.predict_cumulative_hazard(x, self.event_times_).sum(axis=1)


def fit_nodewise_forest(
    x, t, e, names, n_estimators=100, candidate_features=None,
    random_state=0, bootstrap_random_state=0, feature_scores=None,
    per_tree_feature_scores_fn=None, epsilon=0.03,
    min_samples_leaf=5, min_samples_split=10,
):
    """Fit bootstrapped survival trees with fresh weighted candidates per node.

    candidate_features is mtry eligible nonconstant positive-weight candidates
    (or all eligible support if smaller), defaulting to floor(sqrt(p)). This
    eligibility-aware budget differs from native RSF's max_features accounting.
    Integer seeds control separate bootstrap and split/candidate streams.
    Holding bootstrap_random_state fixed
    pairs in-bag samples across priors, mtry values, and random_state values.
    Pass either static feature_scores or per_tree_feature_scores_fn(x,t,e,names).
    Both accept name-keyed mappings (missing=0) or vectors in column order.
    Only finite dense numeric predictors and boolean/0-1 event flags are accepted.
    """
    x = np.asarray(x, dtype=np.float32)
    t = np.asarray(t, dtype=float)
    raw_events = np.asarray(e)
    names = list(names)
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError("x must be a nonempty finite matrix")
    n_samples, n_features = x.shape
    if t.shape != (n_samples,) or not np.isfinite(t).all() or (t < 0).any():
        raise ValueError("t must contain one finite nonnegative time per row")
    if raw_events.shape != (n_samples,) or not np.isin(raw_events, [0, 1]).all():
        raise ValueError("e must contain one boolean or 0-1 event flag per row")
    e = raw_events.astype(bool)
    if len(names) != n_features:
        raise ValueError("names must contain one name per column")
    if feature_scores is not None and per_tree_feature_scores_fn is not None:
        raise ValueError("provide static scores or a per-tree callback, not both")
    if not np.isfinite(epsilon) or not 0 <= epsilon <= 1:
        raise ValueError("epsilon must lie in [0, 1]")
    if candidate_features is None:
        candidate_features = max(1, int(np.sqrt(n_features)))
    for name, value, minimum in (
        ("n_estimators", n_estimators, 1), ("candidate_features", candidate_features, 1),
        ("min_samples_leaf", min_samples_leaf, 1), ("min_samples_split", min_samples_split, 2),
    ):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if candidate_features > n_features:
        raise ValueError("candidate_features exceeds the number of columns")
    static_proposal = _proposal(feature_scores, names, epsilon)
    bootstrap_rng = np.random.default_rng(bootstrap_random_state)
    tree_seeds = np.random.SeedSequence(random_state).spawn(n_estimators)
    unique_times = np.unique(t)
    event_times = np.unique(t[e])
    trees = []
    for tree_seed in tree_seeds:
        in_bag = bootstrap_rng.integers(n_samples, size=n_samples)
        if per_tree_feature_scores_fn is None:
            proposal = static_proposal.copy()
        else:
            scores = per_tree_feature_scores_fn(
                x[in_bag].copy(), t[in_bag].copy(), e[in_bag].copy(), list(names)
            )
            proposal = _proposal(scores, names, epsilon)
        rng = np.random.default_rng(tree_seed)
        root = _Node()
        candidate_samples = []
        rows, counts = np.unique(in_bag, return_counts=True)
        # The tree builder requires float64 weights; values remain integer counts.
        stack = [(root, rows, counts.astype(np.float64))]
        while stack:
            node, rows, weights = stack.pop()
            # sksurv rejects all-censored samples; such nodes have zero hazard.
            if len(rows) >= max(min_samples_split, 2 * min_samples_leaf) and e[rows].any():
                columns = _sample_candidates(rng, proposal, candidate_features, x, rows)
                candidate_samples.append(columns.copy())
            else:
                columns = np.empty(0, dtype=np.intp)
            if len(columns):
                stump = SurvivalTree(
                    max_depth=1, max_features=len(columns),
                    min_samples_leaf=min_samples_leaf, min_samples_split=min_samples_split,
                    random_state=int(rng.integers(np.iinfo(np.int32).max)),
                ).fit(x[np.ix_(rows, columns)], Surv.from_arrays(e[rows], t[rows]),
                      sample_weight=weights)
                if stump.tree_.node_count > 1:
                    node.feature = int(columns[stump.tree_.feature[0]])
                    node.threshold = float(stump.tree_.threshold[0])
                    goes_left = _goes_left(x, rows, node)
                    node.left, node.right = _Node(), _Node()
                    _cache_stump_curves(node.left, stump, stump.tree_.children_left[0], unique_times)
                    _cache_stump_curves(node.right, stump, stump.tree_.children_right[0], unique_times)
                    node.survival = node.chf = None
                    stack.append((node.right, rows[~goes_left], weights[~goes_left]))
                    stack.append((node.left, rows[goes_left], weights[goes_left]))
                    del stump
                    continue
                _cache_stump_curves(node, stump, 0, unique_times)
                del stump
            if node.survival is not None:
                continue
            # Only an unfitted root needs NP fallback; reproduce its bootstrap
            # multiplicities because the public NP functions have no weights.
            repeated_rows = np.repeat(rows, weights.astype(np.intp))
            km_times, km = kaplan_meier_estimator(e[repeated_rows], t[repeated_rows])
            node.survival = _step_values(km_times, km, unique_times, 1.0)
            if e[rows].any():
                na_times, na = nelson_aalen_estimator(e[repeated_rows], t[repeated_rows])
                node.chf = _step_values(na_times, na, unique_times, 0.0)
            else:
                # The library's NA validator rejects zero events; its sum is zero.
                node.chf = np.zeros_like(unique_times)
        trees.append(_Tree(root, in_bag, proposal, candidate_samples))
    return NodewiseForest(trees, unique_times, event_times, names)
