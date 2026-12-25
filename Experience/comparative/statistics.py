"""
对比实验的统计检验与临床效用分析（C8，回应审稿意见 9）。

提供（全部纯 numpy，无 torch 依赖）：
  - bootstrap_c_index          ：患者级重采样下 C-index 的 95% 置信区间
  - paired_c_index_test        ：两模型 C-index 差异的配对 bootstrap 检验
  - survival_calibration       ：在给定时间点的校准表（预测生存 vs 观测生存）
  - decision_curve_analysis    ：IPCW 加权的生存决策曲线（DCA）净收益

C-index 与 Breslow 基线沿用 pipeline.step6_causal_model 的语义：
风险越高预后越差；S(t) = exp(-H0(t) * exp(risk))。
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np


def cindex_vectorized(risk: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
    """向量化 Harrell C-index。可比较对：较早的结局为已观测事件。"""
    risk = np.asarray(risk, dtype=np.float64).ravel()
    time = np.asarray(time, dtype=np.float64).ravel()
    event = np.asarray(event, dtype=np.int64).ravel()
    n = len(risk)
    if n < 2:
        return 0.5
    comp = (event[:, None] == 1) & (time[:, None] < time[None, :])
    conc = comp & (risk[:, None] > risk[None, :])
    total = int(comp.sum())
    if total == 0:
        return 0.5
    return float(conc.sum() / total)


def bootstrap_c_index(
    risk: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """患者级 bootstrap 估计 C-index 的点估计与 95% 分位区间。"""
    risk = np.asarray(risk, dtype=np.float64).ravel()
    time = np.asarray(time, dtype=np.float64).ravel()
    event = np.asarray(event, dtype=np.int64).ravel()
    n = len(risk)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        vals[b] = cindex_vectorized(risk[idx], time[idx], event[idx])
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "c_index": float(cindex_vectorized(risk, time, event)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "bootstrap_mean": float(vals.mean()),
        "bootstrap_std": float(vals.std(ddof=1)) if n_bootstrap > 1 else 0.0,
        "n_bootstrap": int(n_bootstrap),
    }


def paired_c_index_test(
    risk_a: np.ndarray,
    risk_b: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    在同一批 bootstrap 重采样上比较两模型 C-index 差异（配对检验）。
    H0: C(a) = C(b)。返回差异点估计、95% 区间与双侧 p 值。
    """
    risk_a = np.asarray(risk_a, dtype=np.float64).ravel()
    risk_b = np.asarray(risk_b, dtype=np.float64).ravel()
    time = np.asarray(time, dtype=np.float64).ravel()
    event = np.asarray(event, dtype=np.int64).ravel()
    n = len(risk_a)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        ca = cindex_vectorized(risk_a[idx], time[idx], event[idx])
        cb = cindex_vectorized(risk_b[idx], time[idx], event[idx])
        diffs[b] = ca - cb
    diff_point = cindex_vectorized(risk_a, time, event) - cindex_vectorized(
        risk_b, time, event
    )
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_val = 2.0 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0)))
    return {
        "c_index_diff": float(diff_point),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_value": float(p_val),
        "n_bootstrap": int(n_bootstrap),
    }


def _breslow_baseline(
    risk_train: np.ndarray, time_train: np.ndarray, event_train: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Breslow 基线累积风险：返回 (event_times, H0)。"""
    order = np.argsort(time_train)
    t = time_train[order]
    e = event_train[order].astype(np.float64)
    r = risk_train[order]
    hr = np.exp(r)
    cum = np.cumsum(hr[::-1])[::-1]
    h0_incr = np.where(e > 0, 1.0 / np.maximum(cum, 1e-12), 0.0)
    H0 = np.cumsum(h0_incr)
    return t, H0


def _surv_at(risk: np.ndarray, t_eval: float, event_times: np.ndarray, H0: np.ndarray) -> np.ndarray:
    """S(t_eval | risk)，在事件时间网格上取最后一个 <= t_eval 的 H0。"""
    idx = np.searchsorted(event_times, t_eval, side="right") - 1
    h0 = np.where(idx >= 0, H0[np.clip(idx, 0, len(H0) - 1)], 0.0)
    return np.exp(-np.clip(h0 * np.exp(risk), 0.0, 50.0))


def _censoring_km(
    time: np.ndarray, event: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """删失分布的 Kaplan-Meier（把 event 与 censored 互换）：返回 (times, G)。"""
    cens = 1 - np.asarray(event, dtype=np.int64)
    order = np.argsort(time)
    t = time[order]
    c = cens[order]
    n = len(t)
    at_risk = n - np.arange(n)
    G = np.ones(n)
    g = 1.0
    for i in range(n):
        if c[i] == 1:
            g *= 1.0 - 1.0 / max(at_risk[i], 1)
        G[i] = g
    return t, G


def _ipcw_weights(
    time: np.ndarray, event: np.ndarray, t_eval: float
) -> np.ndarray:
    """IPCW 权重：w_i = 1 / G(min(T_i, t_eval))，删失分布由 KM 反转估计。"""
    t_c, G = _censoring_km(time, event)
    idx = np.searchsorted(t_c, np.minimum(time, t_eval), side="right") - 1
    g = np.where(idx >= 0, G[np.clip(idx, 0, len(G) - 1)], 1.0)
    return 1.0 / np.maximum(g, 1e-3)


def survival_calibration(
    risk_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    risk_test: np.ndarray,
    time_test: np.ndarray,
    event_test: np.ndarray,
    t_eval: float,
    n_bins: int = 5,
) -> Dict[str, List[float]]:
    """
    在时间点 t_eval 的校准表：把测试集按预测风险分箱，
    比较每箱预测生存率均值与 IPCW 加权观测生存率（1 - 事件率）。
    """
    et, H0 = _breslow_baseline(risk_train, time_train, event_train)
    pred_s = _surv_at(risk_test, t_eval, et, H0)
    w = _ipcw_weights(time_test, event_test, t_eval)
    y = (time_test <= t_eval).astype(np.float64) * event_test.astype(np.float64)

    order = np.argsort(pred_s)
    pred_s = pred_s[order]
    y = y[order]
    w = w[order]
    n = len(pred_s)
    edges = np.linspace(0, n, n_bins + 1).astype(int)

    pred_mean, obs_surv, n_bin = [], [], []
    for k in range(n_bins):
        lo, hi = edges[k], edges[k + 1]
        if lo >= hi:
            continue
        sl = slice(lo, hi)
        pred_mean.append(float(pred_s[sl].mean()))
        ws = w[sl].sum()
        obs_surv.append(float(1.0 - (y[sl] * w[sl]).sum() / max(ws, 1e-12)))
        n_bin.append(hi - lo)
    return {
        "t_eval": float(t_eval),
        "pred_survival_mean": pred_mean,
        "observed_survival_ipcw": obs_surv,
        "n_per_bin": n_bin,
    }


def decision_curve_analysis(
    risk_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    risk_test: np.ndarray,
    time_test: np.ndarray,
    event_test: np.ndarray,
    t_eval: float,
    thresholds: Optional[np.ndarray] = None,
) -> Dict[str, List[float]]:
    """
    IPCW 加权的生存决策曲线：对每个概率阈值 p_t 计算净收益。
    模型判定 'high-risk'（需干预）当且仅当 1 - S(t|risk) >= p_t。
    """
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)
    et, H0 = _breslow_baseline(risk_train, time_train, event_train)
    pred_s = _surv_at(risk_test, t_eval, et, H0)
    pred_risk = 1.0 - pred_s
    w = _ipcw_weights(time_test, event_test, t_eval)
    y = (time_test <= t_eval).astype(np.float64) * event_test.astype(np.float64)

    n = len(pred_risk)
    nb_model, nb_all, nb_none = [], [], []
    for pt in thresholds:
        treat = pred_risk >= pt
        tp = float(((y * w) * treat).sum())
        fp = float(((1.0 - y) * w * treat).sum())
        nb = (tp - fp * pt / (1.0 - pt)) / max(n, 1)
        nb_model.append(round(nb, 6))
        nb_all.append(round(float((y * w).sum() - ((1.0 - y) * w).sum() * pt / (1.0 - pt)) / max(n, 1), 6))
        nb_none.append(0.0)
    return {
        "t_eval": float(t_eval),
        "thresholds": [round(float(t), 4) for t in thresholds],
        "net_benefit_model": nb_model,
        "net_benefit_treat_all": nb_all,
        "net_benefit_treat_none": nb_none,
    }
