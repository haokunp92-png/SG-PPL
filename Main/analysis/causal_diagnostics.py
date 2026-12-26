"""
因果诊断分析（C5，回应审稿意见 1 与 7）。

对 step5 产出的治疗前协变量做五项诊断：
  1. propensity_overlap        —— 倾向得分（logistic）与治疗组间重叠
  2. standardized_mean_diffs   —— 各协变量标准化均值差（SMD）
  3. e_value                   —— E-value 残余混杂敏感性
  4. schoenfeld_test           —— Cox 比例风险（PH）假设的 Schoenfeld 残差检验
  5. iptw_cox                  —— 逆概率治疗加权 Cox（稳健性）

全部基于 numpy 实现（无 torch/scipy/lifelines/sklearn 依赖），保证在最小环境可复现。
输出一个 JSON 报告（含直方图 bin 数据），便于后续绘图与论文表格。
"""

from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_N_PC = 5
DEFAULT_L2 = 1e-2
DEFAULT_NEWTON_MAX_ITER = 200
DEFAULT_NEWTON_TOL = 1e-6


# --------------------------------------------------------------------------- #
# 基础数学工具（避免依赖 scipy/statsmodels/lifelines）
# --------------------------------------------------------------------------- #
def _logsumexp(a: np.ndarray, axis: Optional[int] = None) -> np.ndarray:
    a_max = np.max(a, axis=axis, keepdims=True) if axis is not None else np.max(a)
    if axis is not None:
        return a_max.squeeze(axis) + np.log(
            np.sum(np.exp(a - a_max), axis=axis)
        )
    return float(a_max + np.log(np.sum(np.exp(a - a_max))))


def _phi(z: float) -> float:
    """标准正态 CDF。"""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _gammp(a: float, x: float) -> float:
    """下正则化不完全 gamma 函数 P(a, x)（用于 chi2 CDF）。"""
    if x < 0 or a <= 0:
        raise ValueError("需要 a>0 且 x>=0")
    if x == 0:
        return 0.0
    # 级数（x < a+1）与连分数（x >= a+1）两支，Numerical Recipes gammp 的纯 Python 版
    eps = 1e-14
    itmax = 1000

    def _gser(a: float, x: float) -> float:
        ap = a
        ssum = 1.0 / a
        delta = ssum
        for _ in range(itmax):
            ap += 1.0
            delta *= x / ap
            ssum += delta
            if abs(delta) < abs(ssum) * eps:
                break
        return ssum * math.exp(-x + a * math.log(x) - math.lgamma(a))

    def _gcf(a: float, x: float) -> float:
        b = x + 1.0 - a
        c = 1.0 / 1e-300
        d = 1.0 / b
        h = d
        for i in range(1, itmax + 1):
            an = -i * (i - a)
            b += 2.0
            d = an * d + b
            if abs(d) < 1e-300:
                d = 1e-300
            c = b + an / c
            if abs(c) < 1e-300:
                c = 1e-300
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < eps:
                break
        return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h

    if x < a + 1.0:
        return _gser(a, x)
    return 1.0 - _gcf(a, x)


def _chi2_sf(x: float, k: float) -> float:
    """chi2 上尾概率（p 值）。"""
    return 1.0 - _gammp(k / 2.0, x / 2.0)


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Pearson 相关与双尾 p 值（Fisher z 变换 + 正态近似）。"""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    n = len(x)
    if n < 3:
        return 0.0, 1.0
    xm = x - x.mean()
    ym = y - y.mean()
    denom = math.sqrt(float(xm @ xm) * float(ym @ ym))
    if denom < 1e-12:
        return 0.0, 1.0
    r = float((xm @ ym) / denom)
    r = max(-0.999999, min(0.999999, r))
    z = 0.5 * math.log((1.0 + r) / (1.0 - r)) * math.sqrt(n - 3)
    p = 2.0 * (1.0 - _phi(abs(z)))
    return r, p


def _roc_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    """AUC（Mann-Whitney U 统计量）。"""
    y = np.asarray(y_true, dtype=np.int64).ravel()
    s = np.asarray(score, dtype=np.float64).ravel()
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def _standardize(X: np.ndarray, mean: Optional[np.ndarray] = None, std: Optional[np.ndarray] = None):
    X = np.asarray(X, dtype=np.float64)
    if mean is None:
        mean = X.mean(axis=0)
    if std is None:
        std = X.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    return (X - mean) / std, mean, std


def _pca(X: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """主成分分析：返回 (scores N×k, components k×d, explained_variance_ratio)。"""
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    Xc = X - X.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    total_var = float((S ** 2).sum())
    ratio = (S[:k] ** 2) / (total_var + 1e-12)
    scores = U[:, :k] * S[:k]
    return scores.astype(np.float64), Vt[:k], ratio.astype(np.float64)


# --------------------------------------------------------------------------- #
# 数据加载与协变量构造
# --------------------------------------------------------------------------- #
def load_step5(step5_pkl: str) -> Dict[str, Any]:
    with open(step5_pkl, "rb") as f:
        return pickle.load(f)


def build_covariates(
    aligned: List[Dict[str, Any]],
    n_pc: int = DEFAULT_N_PC,
) -> Dict[str, Any]:
    """
    从 step5 aligned 构造治疗前协变量矩阵：
    [ajcc(标准化), age(标准化), 图像特征主成分 top-n_pc(标准化)]。
    """
    pids = [str(s["patient_id"]) for s in aligned]
    if "ajcc" not in aligned[0] or "age" not in aligned[0]:
        raise ValueError(
            "step5 aligned 缺少 ajcc/age 字段，请用最新 step5_clinical_fusion.py "
            "重新运行第五步（C4 已新增这两个字段）"
        )
    ajcc = np.array([float(s["ajcc"]) for s in aligned])
    age = np.array([float(s["age"]) for s in aligned])
    youdao = np.array([int(s["youdao"]) for s in aligned])
    deadtime = np.array([float(s["deadtime"]) for s in aligned])
    event = np.array([int(s["event"]) for s in aligned])

    img_key = "img_feat_patient_causal_raw"
    if img_key not in aligned[0]:
        img_key = "img_feat_patient_raw"
    img = np.stack([np.asarray(s[img_key], dtype=np.float64) for s in aligned])

    pc_scores, components, ratio = _pca(img, min(n_pc, img.shape[1]))

    cli = np.column_stack([ajcc, age])
    cli_s, _, _ = _standardize(cli)
    pc_s, _, _ = _standardize(pc_scores)

    X = np.column_stack([cli_s, pc_s])
    feature_names = ["ajcc", "age"] + [f"img_pc{i+1}" for i in range(pc_s.shape[1])]
    raw_vars = {"ajcc": ajcc, "age": age}
    for i in range(pc_s.shape[1]):
        raw_vars[f"img_pc{i+1}"] = pc_scores[:, i]

    return {
        "patient_ids": pids,
        "X": X,
        "feature_names": feature_names,
        "raw_vars": raw_vars,
        "youdao": youdao,
        "deadtime": deadtime,
        "event": event,
        "img_key_used": img_key,
        "pca_explained_variance_ratio": ratio.tolist(),
    }


# --------------------------------------------------------------------------- #
# 1. 倾向得分与重叠
# --------------------------------------------------------------------------- #
def _logistic_newton(
    X: np.ndarray,
    y: np.ndarray,
    l2: float = DEFAULT_L2,
    max_iter: int = DEFAULT_NEWTON_MAX_ITER,
    tol: float = DEFAULT_NEWTON_TOL,
) -> np.ndarray:
    """带 L2 的 logistic 回归 Newton-Raphson。返回系数 beta（含截距？不含截距更稳）。"""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    beta = np.zeros(d)
    for _ in range(max_iter):
        eta = X @ beta
        mu = 1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30)))
        g = X.T @ (mu - y) + l2 * beta
        W = mu * (1.0 - mu)
        H = (X * W[:, None]).T @ X + l2 * np.eye(d)
        step = np.linalg.solve(H, g)
        beta = beta - step
        if float(np.abs(step).max()) < tol:
            break
    return beta


def propensity_diagnostics(
    data: Dict[str, Any],
    n_hist_bins: int = 20,
) -> Dict[str, Any]:
    X = data["X"]
    y = data["youdao"]
    beta = _logistic_newton(X, y)
    ps = 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -30, 30)))

    auc = _roc_auc(y, ps)
    ps0 = ps[y == 0]
    ps1 = ps[y == 1]

    # 重叠直方图 bin 数据（[0,1] 区间）
    edges = np.linspace(0.0, 1.0, n_hist_bins + 1)
    h0, _ = np.histogram(ps0, bins=edges)
    h1, _ = np.histogram(ps1, bins=edges)
    # 重叠系数：两直方图逐 bin 取小再求和
    overlap_coef = float(np.minimum(h0, h1).sum() / max(1.0, h0.sum()))

    # 截尾阈值（IPTW 用）：1% 与 99% 分位
    ps_clipped = np.clip(ps, np.percentile(ps, 1), np.percentile(ps, 99))

    return {
        "ps": ps,
        "ps_clipped": ps_clipped,
        "beta": {f"beta_{nm}": float(b) for nm, b in zip(data["feature_names"], beta)},
        "auc": float(auc),
        "overlap_coefficient": overlap_coef,
        "ps_by_arm": {
            "arm0": {
                "n": int((y == 0).sum()),
                "mean": float(ps0.mean()),
                "min": float(ps0.min()),
                "max": float(ps0.max()),
            },
            "arm1": {
                "n": int((y == 1).sum()),
                "mean": float(ps1.mean()),
                "min": float(ps1.min()),
                "max": float(ps1.max()),
            },
        },
        "histogram": {
            "edges": edges.tolist(),
            "arm0_counts": h0.tolist(),
            "arm1_counts": h1.tolist(),
        },
        "trim_percentile": [1.0, 99.0],
    }


# --------------------------------------------------------------------------- #
# 2. 标准化均值差（SMD）
# --------------------------------------------------------------------------- #
def standardized_mean_differences(data: Dict[str, Any]) -> Dict[str, Any]:
    y = data["youdao"]
    smds = {}
    for nm in data["feature_names"]:
        x = np.asarray(data["raw_vars"][nm], dtype=np.float64)
        x0 = x[y == 0]
        x1 = x[y == 1]
        pooled_var = (x0.var(ddof=1) + x1.var(ddof=1)) / 2.0
        smd = float((x1.mean() - x0.mean()) / math.sqrt(max(pooled_var, 1e-12)))
        smds[nm] = round(smd, 4)
    balanced = {nm: abs(v) < 0.1 for nm, v in smds.items()}
    return {"smd": smds, "threshold": 0.1, "balanced_lt_0.1": balanced}


# --------------------------------------------------------------------------- #
# 3. E-value 敏感性
# --------------------------------------------------------------------------- #
def _evalue_point(rr: float) -> float:
    """VanderWeele & Ding (2017)：E-value。rr 为大于 1 的效应（HR/RR）。"""
    if rr <= 1.0:
        rr = 1.0 / rr if rr > 0 else float("inf")
    return float(rr + math.sqrt(rr * (rr - 1.0)))


def _evalue_ci(rr: float, ci_lo: float, ci_hi: float) -> Dict[str, Any]:
    """对点估计与其 CI 计算 E-value。"""
    e_point = _evalue_point(rr)
    # 与 null 最近的一端：rr>1 用 ci_lo；rr<1 用 ci_hi 取反
    if rr >= 1.0:
        nearest = ci_lo
    else:
        nearest = 1.0 / ci_hi if ci_hi > 0 else float("inf")
    e_ci = _evalue_point(nearest) if nearest > 1.0 else 1.0
    return {
        "rr": float(rr),
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "e_value": round(e_point, 4),
        "e_value_ci_bound": round(e_ci, 4),
    }


# --------------------------------------------------------------------------- #
# Cox 拟合（numpy Newton-Raphson，支持 ridge 与样本权重）
# --------------------------------------------------------------------------- #
def _cox_neg_loglik(
    beta: np.ndarray, X: np.ndarray, t: np.ndarray, e: np.ndarray, w: Optional[np.ndarray]
) -> float:
    risk = X @ beta
    order = np.argsort(-t)  # 时间降序，便于 cumsum 构造风险集
    t_s = t[order]
    e_s = e[order]
    risk_s = risk[order]
    w_s = w[order] if w is not None else np.ones_like(t)
    w_exp = w_s * np.exp(risk_s)
    cum = np.cumsum(w_exp)
    # 对事件个体：loss 项 = w_i * (risk_i - log(cum_i))
    idx_event = np.where(e_s > 0)[0]
    total = 0.0
    for i in idx_event:
        total += w_s[i] * (risk_s[i] - math.log(max(cum[i], 1e-12)))
    return -float(total)


def _cox_grad_hess(
    beta: np.ndarray, X: np.ndarray, t: np.ndarray, e: np.ndarray, w: Optional[np.ndarray]
) -> Tuple[np.ndarray, np.ndarray]:
    n, d = X.shape
    risk = X @ beta
    ww = np.ones(n) if w is None else np.asarray(w, dtype=np.float64)
    order = np.argsort(-t)
    X_s = X[order]
    t_s = t[order]
    e_s = e[order]
    risk_s = risk[order]
    w_s = ww[order]
    w_exp = w_s * np.exp(risk_s)
    cum = np.cumsum(w_exp)

    # 风险集加权均值与二阶矩（从右往左前缀和）
    w_exp_X = X_s * w_exp[:, None]
    cum_X = np.cumsum(w_exp_X, axis=0)
    # 二阶矩：sum w*exp(r) * outer(x,x)；逐事件计算成本高，用前缀和无法直接累加外积。
    # 这里仅对事件个体显式计算（标准牛顿），效率足够（n~数百）。
    grad = np.zeros(d)
    hess = np.zeros((d, d))
    idx_event = np.where(e_s > 0)[0]
    for i in idx_event:
        ci = cum[i]
        mu = cum_X[i] / ci  # 风险集加权均值 (d,)
        grad += w_s[i] * (mu - X_s[i])
        # hess += w_i * [ E[xx'] - mu mu^T ]
        # E[xx'] = sum_{j in R} w_j exp(r_j) x_j x_j^T / c_i
        # 时间降序下风险集 R(t_s[i]) = {j : t_s[j] >= t_s[i]} = 前 i+1 个
        R = np.arange(0, i + 1)
        xr = X_s[R]
        wse = w_exp[R]
        exx = (xr * wse[:, None]).T @ xr / ci
        hess += w_s[i] * (exx - np.outer(mu, mu))
    return grad, hess


def fit_cox_numpy(
    X: np.ndarray,
    t: np.ndarray,
    e: np.ndarray,
    w: Optional[np.ndarray] = None,
    l2: float = 0.0,
    max_iter: int = DEFAULT_NEWTON_MAX_ITER,
    tol: float = DEFAULT_NEWTON_TOL,
) -> Dict[str, Any]:
    """拟合（加权）Cox 比例风险模型，返回 beta 及其渐进协方差。"""
    X = np.asarray(X, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    d = X.shape[1]
    beta = np.zeros(d)
    converged = False
    for _ in range(max_iter):
        g, H = _cox_grad_hess(beta, X, t, e, w)
        g = g + l2 * beta
        H = H + l2 * np.eye(d)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(H) @ g
        beta = beta - step
        if float(np.abs(step).max()) < tol:
            converged = True
            break
    # 信息矩阵 = hess（无惩罚时）；有惩罚时仍用观测信息近似
    _, H = _cox_grad_hess(beta, X, t, e, w)
    H = H + l2 * np.eye(d)
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(H)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return {
        "beta": beta,
        "se": se,
        "hazard_ratio": np.exp(beta),
        "cov": cov,
        "neg_loglik": _cox_neg_loglik(beta, X, t, e, w),
        "converged": bool(converged),
        "n_events": int((e > 0).sum()),
    }


def _cox_hr_ci(fit: Dict[str, Any], alpha: float = 0.05) -> Tuple[float, float, float]:
    """从 Cox 拟合取某系数（默认 treatment 系数）的 HR 与 CI。假设系数在最后一列。"""
    i = len(fit["beta"]) - 1
    beta = fit["beta"][i]
    se = fit["se"][i]
    z = -_normal_quantile(alpha / 2)
    lo = beta - z * se
    hi = beta + z * se
    return float(np.exp(beta)), float(np.exp(lo)), float(np.exp(hi))


def _normal_quantile(p: float) -> float:
    """标准正态分位数（Acklam 近似）。"""
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1-p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


# --------------------------------------------------------------------------- #
# 4. Schoenfeld 残差 PH 检验
# --------------------------------------------------------------------------- #
def _schoenfeld_residuals(
    beta: np.ndarray, X: np.ndarray, t: np.ndarray, e: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """计算每个事件个体的 Schoenfeld 残差（N_events × d）与对应事件时间。"""
    n, d = X.shape
    risk = X @ beta
    order = np.argsort(-t)
    X_s = X[order]
    t_s = t[order]
    e_s = e[order]
    risk_s = risk[order]
    w_exp = np.exp(risk_s)
    cum = np.cumsum(w_exp)
    cum_X = np.cumsum(X_s * w_exp[:, None], axis=0)

    idx_event = np.where(e_s > 0)[0]
    res = np.zeros((len(idx_event), d))
    times = np.zeros(len(idx_event))
    for k, i in enumerate(idx_event):
        mu = cum_X[i] / cum[i]
        res[k] = X_s[i] - mu
        times[k] = t_s[i]
    return res, times


def schoenfeld_test(
    data: Dict[str, Any],
    include_treatment: bool = False,
    l2: float = DEFAULT_L2,
) -> Dict[str, Any]:
    """
    对协变量矩阵做 Cox PH 假设的 Schoenfeld 检验（合并模型）。
    若 include_treatment 则把 treatment 也加入协变量（用于整体模型检验）。
    返回每个协变量的 rho（残差与时间的相关）与 p 值，以及全局近似 chi2 检验。
    """
    X = data["X"]
    t = data["deadtime"]
    e = data["event"]
    if include_treatment:
        X = np.column_stack([X, data["youdao"]])
        names = data["feature_names"] + ["treatment"]
    else:
        names = data["feature_names"]

    fit = fit_cox_numpy(X, t, e, l2=l2)
    res, times = _schoenfeld_residuals(fit["beta"], X, t, e)

    n_events = len(times)
    per_var = {}
    chisq_total = 0.0
    for j, nm in enumerate(names):
        rho, p = _pearson_corr(res[:, j], times)
        z = rho * math.sqrt(max(n_events, 1))
        chisq_total += z * z
        per_var[nm] = {
            "rho": round(float(rho), 4),
            "p_value": round(float(p), 4),
            "violates_ph_at_0.05": bool(p < 0.05),
        }
    df = len(names)
    global_p = _chi2_sf(chisq_total, df)
    return {
        "model": "pooled_cox" + ("_with_treatment" if include_treatment else ""),
        "n_events": n_events,
        "per_variable": per_var,
        "global_chi2": round(float(chisq_total), 4),
        "global_df": df,
        "global_p_value": round(float(global_p), 4),
        "converged": fit["converged"],
    }


def schoenfeld_by_arm(data: Dict[str, Any], l2: float = DEFAULT_L2) -> Dict[str, Any]:
    """分臂 PH 检验（youdao=0 与 youdao=1 分别拟合）。"""
    out = {}
    for arm in (0, 1):
        m = data["youdao"] == arm
        if int(m.sum()) < 8:
            out[f"arm{arm}"] = {"skipped": True, "reason": "样本过少"}
            continue
        sub = {
            "X": data["X"][m],
            "deadtime": data["deadtime"][m],
            "event": data["event"][m],
            "feature_names": data["feature_names"],
        }
        out[f"arm{arm}"] = schoenfeld_test(sub, include_treatment=False, l2=l2)
        out[f"arm{arm}"]["n_patients"] = int(m.sum())
    return out


# --------------------------------------------------------------------------- #
# 5. IPTW-Cox
# --------------------------------------------------------------------------- #
def iptw_cox(
    data: Dict[str, Any],
    ps: np.ndarray,
    ps_clipped: np.ndarray,
    n_bootstrap: int = 200,
    seed: int = 42,
    l2: float = DEFAULT_L2,
) -> Dict[str, Any]:
    """逆概率治疗加权 Cox：treatment 为唯一暴露，权重 = 1/PS(treatment)。"""
    t = data["deadtime"]
    e = data["event"]
    a = data["youdao"]
    w = np.where(a == 1, 1.0 / np.maximum(ps_clipped, 1e-6), 1.0 / np.maximum(1.0 - ps_clipped, 1e-6))
    w = w / w.mean()  # 稳定化

    X = np.column_stack([a])  # 暴露为 treatment
    fit = fit_cox_numpy(X, t, e, w=w, l2=l2)
    hr, lo, hi = _cox_hr_ci(fit)

    # bootstrap CI（重采样患者，重算权重）
    rng = np.random.default_rng(seed)
    n = len(t)
    hrs = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        fit_b = fit_cox_numpy(X[idx], t[idx], e[idx], w=w[idx], l2=l2)
        if fit_b["converged"]:
            hrs.append(float(fit_b["hazard_ratio"][0]))
    lo_b, hi_b = (np.percentile(hrs, 2.5), np.percentile(hrs, 97.5)) if hrs else (float("nan"), float("nan"))

    return {
        "hr_point": float(hr),
        "hr_ci_normal": [float(lo), float(hi)],
        "hr_ci_bootstrap": [float(lo_b), float(hi_b)],
        "n_bootstrap": int(n_bootstrap),
        "n_events": fit["n_events"],
        "converged": fit["converged"],
        "e_value": _evalue_ci(hr, lo, hi),
        "weight_summary": {
            "mean": float(w.mean()),
            "std": float(w.std()),
            "min": float(w.min()),
            "max": float(w.max()),
        },
    }


# --------------------------------------------------------------------------- #
# 主入口：汇总输出
# --------------------------------------------------------------------------- #
def run_diagnostics(
    step5_pkl: str,
    output_dir: str,
    n_pc: int = DEFAULT_N_PC,
    l2: float = DEFAULT_L2,
    n_bootstrap: int = 200,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, Any]:
    data = load_step5(step5_pkl)
    cov = build_covariates(data["aligned"], n_pc=n_pc)

    if verbose:
        print(f"协变量: {cov['feature_names']}（图像特征经 PCA 取前 {n_pc} 维，"
              f"解释方差 {[round(v, 3) for v in cov['pca_explained_variance_ratio']]}）")
        print(f"样本数 {len(cov['patient_ids'])}, 治疗组 {int(cov['youdao'].sum())} / "
              f"对照 {int((1 - cov['youdao']).sum())}, 事件 {int(cov['event'].sum())}")

    prop = propensity_diagnostics(cov)
    smd = standardized_mean_differences(cov)

    # 边际 HR：outcome ~ treatment（未调整），用于 E-value 参照
    X_mar = np.column_stack([cov["youdao"]])
    fit_mar = fit_cox_numpy(X_mar, cov["deadtime"], cov["event"], l2=l2)
    hr_mar, lo_mar, hi_mar = _cox_hr_ci(fit_mar)
    evalue_mar = _evalue_ci(hr_mar, lo_mar, hi_mar)

    # 调整 HR：outcome ~ treatment + ajcc + age + img_pc
    X_adj = np.column_stack([cov["youdao"], cov["X"]])
    fit_adj = fit_cox_numpy(X_adj, cov["deadtime"], cov["event"], l2=l2)
    hr_adj, lo_adj, hi_adj = _cox_hr_ci(fit_adj)
    evalue_adj = _evalue_ci(hr_adj, lo_adj, hi_adj)

    sch_pooled = schoenfeld_test(cov, include_treatment=True, l2=l2)
    sch_by_arm = schoenfeld_by_arm(cov, l2=l2)

    iptw = iptw_cox(cov, prop["ps"], prop["ps_clipped"], n_bootstrap=n_bootstrap, seed=seed, l2=l2)

    report = {
        "cohort": Path(step5_pkl).parent.name,
        "covariates": cov["feature_names"],
        "img_key_used": cov["img_key_used"],
        "pca_explained_variance_ratio": cov["pca_explained_variance_ratio"],
        "n_patients": len(cov["patient_ids"]),
        "n_events": int(cov["event"].sum()),
        "n_treated": int(cov["youdao"].sum()),
        "n_control": int((1 - cov["youdao"]).sum()),
        "propensity": {
            "auc": prop["auc"],
            "overlap_coefficient": prop["overlap_coefficient"],
            "ps_by_arm": prop["ps_by_arm"],
            "histogram": prop["histogram"],
            "beta": prop["beta"],
        },
        "standardized_mean_differences": smd,
        "e_value": {
            "marginal_hr": evalue_mar,
            "adjusted_hr": evalue_adj,
        },
        "schoenfeld_pooled_with_treatment": sch_pooled,
        "schoenfeld_by_arm": sch_by_arm,
        "iptw_cox": iptw,
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "causal_diagnostics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    if verbose:
        print("\n" + "=" * 60)
        print("因果诊断报告")
        print("=" * 60)
        print(f"  倾向得分 AUC:           {prop['auc']:.4f}")
        print(f"  PS 重叠系数:             {prop['overlap_coefficient']:.4f}")
        print(f"  边际 HR (treatment):     {hr_mar:.3f} [{lo_mar:.3f}, {hi_mar:.3f}]")
        print(f"  调整 HR (treatment):     {hr_adj:.3f} [{lo_adj:.3f}, {hi_adj:.3f}]")
        print(f"  调整 HR E-value:         {evalue_adj['e_value']:.3f} (CI 界 {evalue_adj['e_value_ci_bound']:.3f})")
        print(f"  IPTW HR:                 {iptw['hr_point']:.3f} (bootstrap [{iptw['hr_ci_bootstrap'][0]:.3f}, {iptw['hr_ci_bootstrap'][1]:.3f}])")
        print(f"  PH 全局检验 p:           {sch_pooled['global_p_value']:.4f}")
        for nm, v in sch_pooled["per_variable"].items():
            flag = "✗违反" if v["violates_ph_at_0.05"] else "✓通过"
            print(f"    PH {nm:<16} rho={v['rho']:+.3f}  p={v['p_value']:.4f}  {flag}")
        print("=" * 60)
        print(f"报告已保存: {out_path}")

    return report


def main():
    import argparse

    parser = argparse.ArgumentParser(description="因果诊断（意见 1/7）")
    parser.add_argument("--step5_output", default="./output/step5", help="step5 输出目录")
    parser.add_argument("--output", default="./output/diagnostics", help="输出目录")
    parser.add_argument("--n_pc", type=int, default=DEFAULT_N_PC, help="图像特征 PCA 维度")
    parser.add_argument("--l2", type=float, default=DEFAULT_L2, help="Cox/logistic 的 L2 惩罚")
    parser.add_argument("--n_bootstrap", type=int, default=200, help="IPTW bootstrap 次数")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    step5_pkl = Path(args.step5_output) / "step5_aligned_data.pkl"
    if not step5_pkl.exists():
        print(f"错误：未找到 {step5_pkl}，请先运行第五步")
        return
    run_diagnostics(
        step5_pkl=str(step5_pkl),
        output_dir=args.output,
        n_pc=args.n_pc,
        l2=args.l2,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    print("因果诊断完成。")


if __name__ == "__main__":
    main()
