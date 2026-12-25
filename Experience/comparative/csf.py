"""
因果生存森林基线（Cui et al., 2023 的简化实现，纯 numpy）。

结构：T-learner 风格——对每个治疗臂各拟合一棵随机生存森林（Random Survival
Forest, RSF），反事实曲线由对侧森林给出，ITE = RMST 相对差。

说明：这是 "causal survival forest" 的诚实简化版（log-rank 分裂 + bootstrap
+ 特征随机子采样 + 叶节点 Kaplan-Meier），用于与 DH-CaS 对比因果生存基线；
未实现 honest splitting / 双鲁棒等进阶组件，结果解读时需注明。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_MAIN = Path(__file__).resolve().parents[2] / "Main"
if str(_MAIN) not in sys.path:
    sys.path.insert(0, str(_MAIN))

from pipeline.step6_causal_model import (  # noqa: E402
    RMST_TAU_MONTHS,
    compute_c_index,
    compute_rmst,
)

DEFAULT_N_TREES = 100
DEFAULT_MAX_DEPTH = 4
DEFAULT_MIN_LEAF = 10
DEFAULT_N_FEATURES = 8


def _kaplan_meier(times: np.ndarray, events: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Kaplan-Meier 生存曲线：返回 (event_times, survival)。"""
    order = np.argsort(times)
    t = times[order]
    e = events[order].astype(np.float64)
    n = len(t)
    surv = np.ones(n)
    at_risk = n - np.arange(n)
    s = 1.0
    for i in range(n):
        if e[i] > 0:
            s *= 1.0 - 1.0 / max(at_risk[i], 1)
        surv[i] = s
    # 对同一时间的重复值，KM 取该时间最后（最小）生存率
    return t, surv


def _logrank_stat(times: np.ndarray, events: np.ndarray, left: np.ndarray) -> float:
    """二组 log-rank 检验的 chi2 统计量（左组 vs 右组）。"""
    order = np.argsort(times)
    t = times[order]
    e = events[order].astype(np.float64)
    l = left[order].astype(np.float64)
    n = len(t)
    # 从右往左累计 at-risk（>= t_i）
    at_risk = n - np.arange(n)
    n_left = np.cumsum(l[::-1])[::-1]  # left 组中 T >= t_i 的数量
    O1 = 0.0
    E1 = 0.0
    V1 = 0.0
    for i in range(n):
        if e[i] > 0:
            d = 1.0
            p = n_left[i] / max(at_risk[i], 1)
            O1 += d * l[i]
            E1 += d * p
            if at_risk[i] > 1:
                V1 += p * (1.0 - p) * (at_risk[i] - d) / (at_risk[i] - 1.0) * d
    if V1 < 1e-12:
        return 0.0
    z = (O1 - E1) / np.sqrt(V1)
    return float(z * z)


class SurvivalTree:
    """基于 log-rank 分裂的生存树。"""

    def __init__(self, max_depth: int = DEFAULT_MAX_DEPTH, min_leaf: int = DEFAULT_MIN_LEAF):
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.root = None

    def _best_split(self, X: np.ndarray, times: np.ndarray, events: np.ndarray):
        n, d = X.shape
        best = None
        for j in range(d):
            xj = X[:, j]
            cands = np.unique(np.quantile(xj, np.linspace(0.1, 0.9, 9)))
            for thr in cands:
                left = xj <= thr
                if left.sum() < self.min_leaf or (~left).sum() < self.min_leaf:
                    continue
                stat = _logrank_stat(times, events, left)
                if best is None or stat > best[0]:
                    best = (stat, j, thr)
        return best

    def _build(self, X, times, events, depth):
        if depth >= self.max_depth or len(times) < 2 * self.min_leaf:
            return {"leaf": True, "times": times, "events": events}
        split = self._best_split(X, times, events)
        if split is None:
            return {"leaf": True, "times": times, "events": events}
        _, j, thr = split
        left = X[:, j] <= thr
        if left.sum() < self.min_leaf or (~left).sum() < self.min_leaf:
            return {"leaf": True, "times": times, "events": events}
        return {
            "leaf": False,
            "feature": j,
            "threshold": thr,
            "left": self._build(X[left], times[left], events[left], depth + 1),
            "right": self._build(X[~left], times[~left], events[~left], depth + 1),
        }

    def fit(self, X: np.ndarray, times: np.ndarray, events: np.ndarray):
        self.root = self._build(X, times, events, 0)
        return self

    def _traverse(self, x: np.ndarray):
        node = self.root
        while not node["leaf"]:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node

    def predict_km(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        node = self._traverse(x)
        t, s = _kaplan_meier(node["times"], node["events"])
        return t, s


class RandomSurvivalForest:
    """bootstrap + 特征随机子采样的随机生存森林。"""

    def __init__(
        self,
        n_trees: int = DEFAULT_N_TREES,
        max_depth: int = DEFAULT_MAX_DEPTH,
        min_leaf: int = DEFAULT_MIN_LEAF,
        n_features: int = DEFAULT_N_FEATURES,
        seed: int = 42,
    ):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.n_features = n_features
        self.seed = seed
        self.trees: List[SurvivalTree] = []
        self.global_grid = None

    def fit(self, X: np.ndarray, times: np.ndarray, events: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        times = np.asarray(times, dtype=np.float64)
        events = np.asarray(events, dtype=np.int64)
        n, d = X.shape
        self.global_grid = np.unique(times)
        rng = np.random.default_rng(self.seed)
        n_feat = min(self.n_features, d)
        self.trees = []
        for _ in range(self.n_trees):
            idx = rng.integers(0, n, size=n)
            feats = rng.choice(d, size=n_feat, replace=False)
            Xs = X[np.ix_(idx, feats)]
            tree = SurvivalTree(self.max_depth, self.min_leaf)
            tree.feature_indices = feats
            tree.fit(Xs, times[idx], events[idx])
            self.trees.append(tree)
        return self

    def _predict_km_avg(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """多树平均 KM（在全局时间网格上阶梯取值）。"""
        grid = self.global_grid
        surv_sum = np.zeros_like(grid, dtype=np.float64)
        cnt = 0
        for tree in self.trees:
            t, s = tree.predict_km(x[tree.feature_indices])
            # KM 阶梯：对每个 grid 点取 <= 该点的最后一个 s
            idx = np.searchsorted(t, grid, side="right") - 1
            vals = np.where(idx >= 0, s[np.clip(idx, 0, len(s) - 1)], 1.0)
            surv_sum += vals
            cnt += 1
        return grid, surv_sum / max(cnt, 1)

    def predict_risk(self, X: np.ndarray, tau: float = RMST_TAU_MONTHS) -> np.ndarray:
        """风险分数 = -log(S(tau))（平均 KM）。"""
        risks = np.zeros(len(X), dtype=np.float64)
        for i, x in enumerate(X):
            grid, surv = self._predict_km_avg(x)
            idx = np.searchsorted(grid, tau, side="right") - 1
            s = surv[max(idx, 0)] if idx >= 0 else 1.0
            risks[i] = -np.log(max(s, 1e-6))
        return risks

    def predict_km(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self._predict_km_avg(x)


class CausalSurvivalForest:
    """T-learner 风格因果生存森林：每臂一个 RSF。"""

    def __init__(
        self,
        n_trees: int = DEFAULT_N_TREES,
        max_depth: int = DEFAULT_MAX_DEPTH,
        min_leaf: int = DEFAULT_MIN_LEAF,
        n_features: int = DEFAULT_N_FEATURES,
        seed: int = 42,
    ):
        self.forest0 = RandomSurvivalForest(n_trees, max_depth, min_leaf, n_features, seed)
        self.forest1 = RandomSurvivalForest(n_trees, max_depth, min_leaf, n_features, seed + 1)

    def fit(self, X: np.ndarray, times: np.ndarray, events: np.ndarray, youdao: np.ndarray):
        m0 = youdao == 0
        m1 = youdao == 1
        self.forest0.fit(X[m0], times[m0], events[m0])
        self.forest1.fit(X[m1], times[m1], events[m1])
        return self

    def predict_risk(self, X: np.ndarray, youdao: np.ndarray, tau: float = RMST_TAU_MONTHS) -> np.ndarray:
        """事实臂风险（按各自治疗臂选森林）。"""
        risks = np.zeros(len(X), dtype=np.float64)
        for i in range(len(X)):
            forest = self.forest1 if youdao[i] == 1 else self.forest0
            grid, surv = forest.predict_km(X[i])
            idx = np.searchsorted(grid, tau, side="right") - 1
            s = surv[max(idx, 0)] if idx >= 0 else 1.0
            risks[i] = -np.log(max(s, 1e-6))
        return risks

    def predict_ite(self, X: np.ndarray, youdao: np.ndarray, tau: float = RMST_TAU_MONTHS) -> np.ndarray:
        """ITE = (RMST_cf - RMST_fact) / max(|RMST_fact|, eps)。"""
        ites = np.zeros(len(X), dtype=np.float64)
        for i in range(len(X)):
            f_fact = self.forest1 if youdao[i] == 1 else self.forest0
            f_cf = self.forest0 if youdao[i] == 1 else self.forest1
            gt, gs = f_fact.predict_km(X[i])
            rmst_f = compute_rmst(gt, gs, tau)
            gt2, gs2 = f_cf.predict_km(X[i])
            rmst_c = compute_rmst(gt2, gs2, tau)
            ites[i] = (rmst_c - rmst_f) / max(abs(rmst_f), 1e-6)
        return ites


def train_csf(
    dataset,
    n_trees: int = DEFAULT_N_TREES,
    max_depth: int = DEFAULT_MAX_DEPTH,
    min_leaf: int = DEFAULT_MIN_LEAF,
    n_features: int = DEFAULT_N_FEATURES,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[CausalSurvivalForest, Dict[str, Any]]:
    """在训练集上拟合 CSF，返回 (model, history)。"""
    X = dataset.X[dataset.split["train"]]
    times = dataset.time[dataset.split["train"]]
    events = dataset.event[dataset.split["train"]]
    youdao = dataset.youdao[dataset.split["train"]]

    model = CausalSurvivalForest(n_trees, max_depth, min_leaf, n_features, seed).fit(
        X, times, events, youdao
    )

    c_index = {}
    for name in ("train", "val", "test"):
        idx = dataset.split[name]
        if len(idx) < 2:
            c_index[name] = float("nan")
            continue
        risk = model.predict_risk(dataset.X[idx], dataset.youdao[idx])
        c_index[name] = float(compute_c_index(risk, dataset.time[idx], dataset.event[idx]))

    history = {
        "model": "causal_survival_forest",
        "c_index": c_index,
        "hyperparams": {
            "n_trees": n_trees,
            "max_depth": max_depth,
            "min_leaf": min_leaf,
            "n_features": n_features,
            "seed": seed,
        },
    }
    if verbose:
        print(
            f"  CausalSurvivalForest: n_trees={n_trees}, max_depth={max_depth}, "
            f"min_leaf={min_leaf}, n_features={n_features}"
        )
    return model, history
