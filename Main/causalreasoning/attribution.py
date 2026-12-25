"""
ITE 值因果归因核心模块（C4 修复版）

对 step6 / 端到端模型的 ITE（RMST 相对增量）做 Integrated Gradients 归因：
- 归因对象：ITE（而非单臂 log-risk）
- 归因输入：治疗无关表征（joint_feat_causal / 图像+临床 causal 输入，不含 youdao）
- 模态拆分：分别对图像输入与临床输入做 IG（不再用 75% 硬编码拆分）
- 临床变量：仅 ajcc 与 age（不含 treatment）
- superpixel：端到端模型下用节点特征对 ITE 的梯度贡献；staged 回退用 L2 范数近似并显式标注

注意：step6 pickle 数据键统一为 ITE（向后兼容旧的 "IC" 键）。
"""

import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from captum.attr import IntegratedGradients

# 导入 step6 / step5 的模型与常量
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.step6_causal_model import DualHeadCausalSurvival, D_JOINT, RMST_TAU_MONTHS
from pipeline.step5_clinical_fusion import D_AJCC_EMB

D_HIDDEN = 64
HEAD_HIDDEN = 32
ITE_EPS = 1e-6


def _layer_norm_torch(x: torch.Tensor) -> torch.Tensor:
    """与 step5 _layer_norm 一致的 LayerNorm（无仿射参数）。x: (B, d)。"""
    mean = x.mean(dim=1, keepdim=True)
    std = x.std(dim=1, unbiased=False, keepdim=True)
    return (x - mean) / (std + 1e-6)


class ICAttributor:
    """ITE 值归因器（类名保留 ICAttributor 以兼容现有导入）。"""

    def __init__(
        self,
        step5_path: Path,
        step6_path: Path,
        step2_path: Path,
        method: str = "integrated_gradients",
        device: Optional[str] = None,
        n_steps: int = 50,
    ):
        self.step5_path = step5_path
        self.step6_path = step6_path
        self.step2_path = step2_path
        self.method = method
        self.n_steps = n_steps
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.data = None
        self.step2_data = None
        self.results_dict = {}
        self.step6_model = None
        self.e2e_model = None
        self._times_t = None
        self._H0_t = None
        self._fp_causal_tensors = None
        self._load_data()

    # ------------------------------------------------------------------ #
    # 数据与模型加载
    # ------------------------------------------------------------------ #
    def _load_data(self):
        with open(self.step5_path, "rb") as f:
            self.data = pickle.load(f)

        try:
            with open(self.step2_path, "rb") as f:
                self.step2_data = pickle.load(f)
            print(f"✅ 已加载 step2 数据用于 per-superpixel 归因: {self.step2_path.name}")
        except Exception as e:
            print(f"警告: 无法加载 step2 数据 ({e})，superpixel 归因将降级")
            self.step2_data = None

        results_path = self.step6_path / "step6_counterfactual_results.pkl"
        if results_path.exists():
            with open(results_path, "rb") as f:
                results_list = pickle.load(f)
                self.results_dict = {str(r["patient_id"]): r for r in results_list}
        else:
            print(f"警告: 未找到反事实结果文件 {results_path}")

        model_path = self.step6_path / "step6_model.pt"
        if not model_path.exists():
            raise FileNotFoundError(
                f"未找到 step6 模型文件: {model_path}\n"
                f"请先运行 run_step6.py 或 run_step6_end_to_end.py 生成模型"
            )

        checkpoint = torch.load(model_path, map_location=self.device)
        state_dict = checkpoint.get("state_dict")
        d_joint = checkpoint.get("d_joint", D_JOINT)
        if state_dict is None:
            raise ValueError("checkpoint 中未找到 state_dict")

        self.step6_model = DualHeadCausalSurvival(
            d_in=d_joint, d_hidden=D_HIDDEN, head_hidden=HEAD_HIDDEN
        ).to(self.device)
        self.step6_model.load_state_dict(state_dict, strict=False)
        self.step6_model.eval()
        print(f"✅ 已加载 step6 双头 Cox 模型 (d_joint={d_joint})")

        # 优先加载端到端模型（含 GNN + 融合 + 双头），使 superpixel 梯度归因成为可能
        self.e2e_model = None
        e2e_path = self.step6_path / "end_to_end_model.pt"
        if e2e_path.exists():
            try:
                from pipeline.end_to_end import SGPPLEndToEnd

                ckpt = torch.load(e2e_path, map_location=self.device)
                cfg = ckpt.get("config") or {}
                head_hidden = int(cfg.get("head_hidden", HEAD_HIDDEN))
                pooling = str(cfg.get("pooling", "mean"))
                fusion = str(cfg.get("fusion", "gated"))
                head_mode = str(cfg.get("head_mode", "dual"))
                model = SGPPLEndToEnd(
                    head_hidden=head_hidden,
                    pooling=pooling,
                    fusion=fusion,
                    head_mode=head_mode,
                ).to(self.device)
                model.load_state_dict(ckpt["state_dict"], strict=False)
                model.eval()
                self.e2e_model = model
                print("✅ 已加载端到端模型 end_to_end_model.pt（superpixel 梯度归因可用）")
            except Exception as e:
                print(f"警告: 加载端到端模型失败 ({e})，superpixel 归因降级为 L2 范数近似")

        self._infer_baseline()

    # ------------------------------------------------------------------ #
    # 可微 ITE 前向（共享 Breslow 基线由反事实结果反推）
    # ------------------------------------------------------------------ #
    def _infer_baseline(self):
        """从 step6 反事实结果反推共享 Breslow 基线 H0(t)（所有患者共用同一基线）。"""
        times = None
        h0_list = []
        for r in self.results_dict.values():
            if r.get("S_factual") is None or r.get("times") is None or r.get("fact_risk") is None:
                continue
            times = np.asarray(r["times"], dtype=np.float64)
            S = np.clip(np.asarray(r["S_factual"], dtype=np.float64), 1e-9, 1.0)
            hr = np.exp(np.clip(float(r["fact_risk"]), -50.0, 50.0))
            h0 = -np.log(S) / max(hr, 1e-12)
            h0_list.append(h0)
        if times is None or not h0_list:
            times = np.array([0.0], dtype=np.float64)
            H0 = np.array([0.0], dtype=np.float64)
        else:
            H0 = np.median(np.stack(h0_list), axis=0)
            H0 = np.maximum.accumulate(H0)  # 单调不减修正

        self._times_t = torch.tensor(times, dtype=torch.float32).to(self.device)
        self._H0_t = torch.tensor(H0, dtype=torch.float32).to(self.device)

    def _surv_torch(self, risk: torch.Tensor) -> torch.Tensor:
        """S(t | r) = exp(-H0(t) * exp(r))。risk: (B,) → (B, T)。"""
        H0 = self._H0_t.unsqueeze(0)  # (1, T)
        hr = torch.exp(risk.unsqueeze(1))  # (B, 1)
        return torch.exp(-torch.clamp(H0 * hr, min=0.0, max=50.0))

    def _rmst_torch(self, S: torch.Tensor) -> torch.Tensor:
        """阶梯积分 RMST = ∫₀^τ S(t) dt（与 compute_rmst 一致）。S: (B, T) → (B,)。"""
        times = self._times_t  # (T,)
        B, T = S.shape
        tau = float(RMST_TAU_MONTHS)
        starts = torch.cat(
            [torch.zeros(B, 1, device=S.device), times[:-1].unsqueeze(0).expand(B, T - 1)],
            dim=1,
        )
        ends = torch.clamp(times.unsqueeze(0).expand(B, T), max=tau)
        dt = torch.clamp(ends - starts, min=0.0)
        S_prev = torch.cat([torch.ones(B, 1, device=S.device), S[:, :-1]], dim=1)
        area = (dt * S_prev).sum(dim=1)
        tail = torch.clamp(tau - times[-1], min=0.0)
        return area + tail * S[:, -1]

    def _ite_from_risks(
        self, r0: torch.Tensor, r1: torch.Tensor, youdao: torch.Tensor
    ) -> torch.Tensor:
        """由两臂 log-risk 计算 ITE = (RMST_cf - RMST_fact) / max(|RMST_fact|, eps)。"""
        youdao = youdao.to(r0.device)
        fact = torch.where(youdao == 1, r1, r0)
        cf = torch.where(youdao == 1, r0, r1)
        rmst_f = self._rmst_torch(self._surv_torch(fact))
        rmst_c = self._rmst_torch(self._surv_torch(cf))
        denom = torch.clamp(rmst_f.abs(), min=ITE_EPS)
        return (rmst_c - rmst_f) / denom

    # ------------------------------------------------------------------ #
    # 前向函数（供 Captum IntegratedGradients 调用）
    # ------------------------------------------------------------------ #
    def _make_joint_forward(self, youdao: int):
        """joint_feat_causal → ITE 的可微前向。"""

        def f(z: torch.Tensor) -> torch.Tensor:
            r0, r1 = self.step6_model(z)
            youdao_t = torch.tensor([youdao], dtype=torch.long, device=z.device)
            return self._ite_from_risks(r0, r1, youdao_t)

        return f

    def _fusion_params_tensors(self, params: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
        return {
            k: torch.tensor(np.asarray(v, dtype=np.float32)).to(self.device)
            for k, v in params.items()
        }

    def _fusion_components(
        self,
        img: torch.Tensor,
        cli: torch.Tensor,
        fp: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """与 step5 fuse_modalities_interaction_components 一致的可微交叉门控融合。"""
        u = img @ fp["W_img"].t() + fp["b_img"]
        v = cli @ fp["W_cli"].t() + fp["b_cli"]
        gamma = torch.sigmoid(torch.clamp(cli @ fp["W_gate"].t() + fp["b_gate"], -20.0, 20.0))
        pre = u * gamma + v + 0.5 * u * v
        return _layer_norm_torch(pre)

    def _make_img_forward(self, cli_fixed: torch.Tensor, fp: Dict[str, torch.Tensor], youdao: int):
        """图像输入 → ITE（临床固定为该患者值）。"""

        def f(img: torch.Tensor) -> torch.Tensor:
            z = self._fusion_components(img, cli_fixed, fp)
            r0, r1 = self.step6_model(z)
            youdao_t = torch.tensor([youdao], dtype=torch.long, device=img.device)
            return self._ite_from_risks(r0, r1, youdao_t)

        return f

    def _make_cli_forward(self, img_fixed: torch.Tensor, fp: Dict[str, torch.Tensor], youdao: int):
        """临床输入 → ITE（图像固定为该患者值）。"""

        def f(cli: torch.Tensor) -> torch.Tensor:
            z = self._fusion_components(img_fixed, cli, fp)
            r0, r1 = self.step6_model(z)
            youdao_t = torch.tensor([youdao], dtype=torch.long, device=cli.device)
            return self._ite_from_risks(r0, r1, youdao_t)

        return f

    def _make_img_forward_e2e(self, c_fixed: torch.Tensor, youdao: int):
        """端到端模型：图像表示 g_p → ITE（临床 c 固定为该患者值）。"""

        def f(g_p: torch.Tensor) -> torch.Tensor:
            model = self.e2e_model
            u = model.W_img(g_p)
            v = model.W_cli(c_fixed)
            gamma = torch.sigmoid(model.W_gate(c_fixed))
            z = model.ln(u * gamma + v + 0.5 * u * v)
            r0, r1 = model.survival(z)
            youdao_t = torch.tensor([youdao], dtype=torch.long, device=g_p.device)
            return self._ite_from_risks(r0, r1, youdao_t)

        return f

    def _make_cli_forward_e2e(self, g_fixed: torch.Tensor, youdao: int):
        """端到端模型：临床表示 c → ITE（图像 g_p 固定为该患者值）。"""

        def f(c: torch.Tensor) -> torch.Tensor:
            model = self.e2e_model
            u = model.W_img(g_fixed)
            v = model.W_cli(c)
            gamma = torch.sigmoid(model.W_gate(c))
            z = model.ln(u * gamma + v + 0.5 * u * v)
            r0, r1 = model.survival(z)
            youdao_t = torch.tensor([youdao], dtype=torch.long, device=c.device)
            return self._ite_from_risks(r0, r1, youdao_t)

        return f

    def _run_ig(self, forward_fn, input_tensor: torch.Tensor) -> np.ndarray:
        """对给定前向与输入执行 Integrated Gradients，返回 numpy 归因向量。"""
        ig = IntegratedGradients(forward_fn)
        with torch.set_grad_enabled(True):
            attr = ig.attribute(
                input_tensor,
                target=None,
                n_steps=self.n_steps,
                method="riemann_trapezoid",
                internal_batch_size=1,
                return_convergence_delta=False,
            )
        return attr.detach().cpu().numpy().flatten()

    # ------------------------------------------------------------------ #
    # 主入口
    # ------------------------------------------------------------------ #
    def attribute_patient(self, patient_id: str) -> Dict[str, Any]:
        """对指定患者进行 ITE 值归因。"""
        patient_data = self._find_patient(patient_id)
        result = self.results_dict.get(str(patient_id), {})
        ite_value = float(result.get("ITE", result.get("IC", 0.0)))
        youdao = int(patient_data.get("youdao", 0))

        # 1. 联合级 IG（joint_feat_causal → ITE）：仅 staged 路径有意义。
        #    端到端下 z_joint 由端到端融合参数生成，staged joint_feat_causal 不适用，跳过。
        joint_ig_attr = None if self.e2e_model is not None else self._joint_ite_ig(patient_data, youdao)

        # 2. 输入级 IG：图像与临床分别归因（真实模态拆分，不含 youdao）
        img_attr, clinical_contrib, img_summary = self._input_level_ig(patient_data, youdao)

        # 3. superpixel 归因（端到端梯度 > L2 近似）
        slice_importance, per_superpixel_importance = self._compute_per_superpixel_importance(
            patient_id, patient_data
        )

        sp_method = "gradient" if self.e2e_model is not None else "l2_norm_approximation"
        return {
            "patient_id": patient_id,
            "ic_value": ite_value,  # 字段名保留 ic_value 以兼容旧调用方；语义为 ITE
            "slice_importance": slice_importance,
            "per_superpixel_importance": per_superpixel_importance,
            "clinical_contribution": clinical_contrib,  # 仅 ajcc/age，不含 treatment
            "image_attribution_summary": img_summary,
            "notes": (
                f"ITE = {ite_value:.4f} | 归因对象=ITE(RMST相对差) | 输入=治疗无关 | "
                f"临床仅 ajcc/age | superpixel={sp_method}"
            ),
            "method_used": "ig_ite_end_to_end" if self.e2e_model is not None else "ig_ite_staged",
            "joint_ig_attr_norm": float(np.abs(joint_ig_attr).sum()) if joint_ig_attr is not None else None,
            "slice_info": self._extract_slice_info(patient_id),
        }

    def _find_patient(self, patient_id: str) -> Dict[str, Any]:
        for sample in self.data.get("aligned", []):
            if str(sample.get("patient_id")) == str(patient_id):
                return sample
        raise ValueError(f"未在 step5 中找到患者 {patient_id}")

    def _joint_ite_ig(self, patient_data: Dict, youdao: int) -> Optional[np.ndarray]:
        """对 joint_feat_causal 做 ITE 的 IG。"""
        if self.step6_model is None:
            return None
        z_key = "joint_feat_causal" if "joint_feat_causal" in patient_data else "joint_feat"
        z_np = np.asarray(patient_data[z_key], dtype=np.float32)
        z = torch.tensor(z_np).float().unsqueeze(0).to(self.device).requires_grad_(True)
        return self._run_ig(self._make_joint_forward(youdao), z)

    def _input_level_ig(self, patient_data: Dict, youdao: int) -> Tuple[Optional[np.ndarray], Dict, Dict]:
        """分别对图像输入与临床输入做 ITE 的 IG，得到真实模态贡献。

        优先使用端到端模型的融合参数（与模型实际前向一致）；无端到端模型时
        回退到 step5 的固定随机 fusion_params（staged 兼容）。
        """
        if self.e2e_model is not None:
            try:
                return self._input_level_ig_e2e(patient_data, youdao)
            except Exception as e:
                print(f"端到端输入级归因失败，回退 staged fusion_params: {e}")
        return self._input_level_ig_staged(patient_data, youdao)

    def _input_level_ig_e2e(self, patient_data: Dict, youdao: int) -> Tuple[Optional[np.ndarray], Dict, Dict]:
        """用端到端模型的融合参数对图像表示 g_p 与临床表示 c 做 ITE 的 IG。"""
        model = self.e2e_model
        if getattr(model, "fusion", "gated") != "gated" or getattr(model, "head_mode", "dual") != "dual":
            raise ValueError("输入级归因仅支持主模型（gated+dual）")
        patient_id = str(patient_data["patient_id"])
        if self.step2_data is None or patient_id not in self.step2_data:
            raise ValueError("缺少 step2 图数据")
        device = self.device

        # 计算该患者的图像表示 g_p 与临床表示 c（端到端表示，与模型前向一致）
        embs = []
        for g in self.step2_data[patient_id].values():
            x = torch.tensor(
                np.asarray(g["node_feat_init_slice"], dtype=np.float32)
            ).to(device)
            ei = torch.tensor(np.asarray(g["edge_index"], dtype=np.int64)).to(device)
            embs.append(model.gnn(x, ei))
        g_p = model._pool_slices(torch.stack(embs)).detach()  # (d_slice,)

        ajcc = int(patient_data["ajcc"])
        age = float(patient_data["age"])
        ajcc_idx = torch.tensor(ajcc, dtype=torch.long, device=device)
        age_norm = torch.tensor(age / 100.0, dtype=torch.float32, device=device)
        c = torch.cat([model.ajcc_emb(ajcc_idx), age_norm], dim=0).detach()  # (d_cli,)

        g_var = g_p.unsqueeze(0).requires_grad_(True)
        c_fixed = c.unsqueeze(0).detach()
        attr_img = self._run_ig(self._make_img_forward_e2e(c_fixed, youdao), g_var)

        c_var = c.unsqueeze(0).requires_grad_(True)
        g_fixed = g_p.unsqueeze(0).detach()
        attr_cli = self._run_ig(self._make_cli_forward_e2e(g_fixed, youdao), c_var)

        img_mass = float(np.abs(attr_img).sum())
        cli_mass = float(np.abs(attr_cli).sum())
        total = img_mass + cli_mass + 1e-8
        rho_img = img_mass / total
        rho_cli = cli_mass / total

        # 临床变量仅 ajcc（前 D_AJCC_EMB 维嵌入）与 age（第 D_AJCC_EMB 维）；不含 treatment
        ajcc_score = float(np.linalg.norm(attr_cli[:D_AJCC_EMB]))
        age_score = float(abs(attr_cli[D_AJCC_EMB]))
        s = ajcc_score + age_score + 1e-8
        clinical_contrib = {"ajcc": round(ajcc_score / s, 4), "age": round(age_score / s, 4)}

        summary = {
            "image_contribution": round(rho_img, 4),
            "clinical_contribution": round(rho_cli, 4),
            "attr_vector": attr_img.tolist(),
            "method": "ig_input_level_ite_e2e",
        }
        return attr_img, clinical_contrib, summary

    def _input_level_ig_staged(self, patient_data: Dict, youdao: int) -> Tuple[Optional[np.ndarray], Dict, Dict]:
        """staged 回退：用 step5 的固定随机 fusion_params 做输入级 IG。"""
        branch = patient_data.get("attribution_branch") or {}
        fp_np = branch.get("fusion_params_causal") if branch.get("mode") == "interaction_gated_cross" else None

        if self.step6_model is None or fp_np is None:
            summary = {
                "image_contribution": 0.5,
                "clinical_contribution": 0.5,
                "method": "unavailable_no_fusion_params",
            }
            return None, {"ajcc": 0.5, "age": 0.5}, summary

        fp = self._fusion_params_tensors(fp_np)
        img_np = np.asarray(patient_data["img_feat_patient_causal_raw"], dtype=np.float32)
        cli_np = np.asarray(patient_data["clinic_feat_causal_raw"], dtype=np.float32)

        img_t = torch.tensor(img_np).float().unsqueeze(0).to(self.device).requires_grad_(True)
        cli_t = torch.tensor(cli_np).float().unsqueeze(0).to(self.device).requires_grad_(True)
        img_fixed = torch.tensor(img_np).float().unsqueeze(0).to(self.device).detach()
        cli_fixed = torch.tensor(cli_np).float().unsqueeze(0).to(self.device).detach()

        attr_img = self._run_ig(self._make_img_forward(cli_fixed, fp, youdao), img_t)
        attr_cli = self._run_ig(self._make_cli_forward(img_fixed, fp, youdao), cli_t)

        img_mass = float(np.abs(attr_img).sum())
        cli_mass = float(np.abs(attr_cli).sum())
        total = img_mass + cli_mass + 1e-8
        rho_img = img_mass / total
        rho_cli = cli_mass / total

        # 临床变量仅 ajcc（前 D_AJCC_EMB 维嵌入）与 age（第 D_AJCC_EMB 维）；不含 treatment
        ajcc_score = float(np.linalg.norm(attr_cli[:D_AJCC_EMB]))
        age_score = float(abs(attr_cli[D_AJCC_EMB]))
        s = ajcc_score + age_score + 1e-8
        clinical_contrib = {"ajcc": round(ajcc_score / s, 4), "age": round(age_score / s, 4)}

        summary = {
            "image_contribution": round(rho_img, 4),
            "clinical_contribution": round(rho_cli, 4),
            "attr_vector": attr_img.tolist(),
            "method": "ig_input_level_ite",
        }
        return attr_img, clinical_contrib, summary

    # ------------------------------------------------------------------ #
    # superpixel 归因
    # ------------------------------------------------------------------ #
    def _compute_per_superpixel_importance(self, patient_id: str, patient_data: Dict):
        if (
            self.e2e_model is not None
            and self.step2_data is not None
            and str(patient_id) in self.step2_data
        ):
            try:
                return self._e2e_node_saliency(patient_id, patient_data)
            except Exception as e:
                print(f"端到端 superpixel 梯度归因失败，回退 L2 近似: {e}")
        return self._l2_node_importance(patient_id)

    def _e2e_node_saliency(self, patient_id: str, patient_data: Dict):
        """端到端模型下，用 superpixel 节点特征对 ITE 的梯度作为节点贡献。"""
        model = self.e2e_model
        if getattr(model, "fusion", "gated") != "gated" or getattr(model, "head_mode", "dual") != "dual":
            raise ValueError("superpixel 梯度归因仅支持主模型（gated+dual）")
        slices = self.step2_data[str(patient_id)]
        if not slices:
            raise ValueError("患者无切片")
        device = self.device
        ajcc = int(patient_data["ajcc"])
        age = float(patient_data["age"])
        youdao = int(patient_data["youdao"])

        xs = []
        embs = []
        for sid, g in slices.items():
            x = torch.tensor(
                np.asarray(g["node_feat_init_slice"], dtype=np.float32)
            ).to(device).requires_grad_(True)
            ei = torch.tensor(np.asarray(g["edge_index"], dtype=np.int64)).to(device)
            xs.append((sid, x))
            embs.append((sid, model.gnn(x, ei)))

        g_p = model._pool_slices(torch.stack([e for _, e in embs]))
        ajcc_idx = torch.tensor(ajcc, dtype=torch.long, device=device)
        age_norm = torch.tensor(age / 100.0, dtype=torch.float32, device=device)
        c = torch.cat([model.ajcc_emb(ajcc_idx), age_norm], dim=0)
        u = model.W_img(g_p)
        v = model.W_cli(c)
        gamma = torch.sigmoid(model.W_gate(c))
        z = model.ln(u * gamma + v + 0.5 * u * v)

        h = model.survival.encode(z.unsqueeze(0)).squeeze(0)
        r0 = model.survival.head_0(h).squeeze(-1)
        r1 = model.survival.head_1(h).squeeze(-1)
        youdao_t = torch.tensor([youdao], dtype=torch.long, device=device)
        ite = self._ite_from_risks(r0.view(1), r1.view(1), youdao_t)
        ite.backward()

        per_superpixel = {}
        slice_importance = {}
        for sid, x in xs:
            grad = x.grad
            if grad is None:
                contrib = np.zeros(x.shape[0], dtype=np.float64)
            else:
                contrib = np.abs(grad.detach().cpu().numpy()).sum(axis=1)
            per_superpixel[sid] = {int(i): float(v) for i, v in enumerate(contrib)}
            slice_importance[sid] = float(contrib.sum())

        total = sum(slice_importance.values()) or 1.0
        slice_importance = {k: round(v / total, 4) for k, v in slice_importance.items()}
        print(f"已用端到端梯度计算 {len(slice_importance)} 个切片的 superpixel 归因")
        return slice_importance, per_superpixel

    def _l2_node_importance(self, patient_id: str):
        """staged 回退：node embedding 的 L2 范数近似（显式标注为近似，非 ITE 梯度）。"""
        if self.step2_data is None or str(patient_id) not in self.step2_data:
            return {"": 1.0}, {}
        slices = self.step2_data[str(patient_id)]
        slice_importance = {}
        per_superpixel = {}
        for sid, g in slices.items():
            node_feat = g.get("node_feat_init_slice")
            if node_feat is None or np.asarray(node_feat).size == 0:
                slice_importance[sid] = 0.0
                per_superpixel[sid] = {}
                continue
            node_feat = np.asarray(node_feat)
            norms = np.linalg.norm(node_feat, axis=1)
            node_importance = norms / (norms.sum() + 1e-8)
            per_superpixel[sid] = {int(i): float(v) for i, v in enumerate(node_importance)}
            slice_importance[sid] = float(node_importance.mean())
        total = sum(slice_importance.values()) or 1.0
        slice_importance = {k: round(v / total, 4) for k, v in slice_importance.items()}
        print("staged 回退：使用 node embedding L2 范数近似 superpixel 归因")
        return slice_importance, per_superpixel

    def _extract_slice_info(self, patient_id: str) -> Dict[str, Dict]:
        """真实切片元信息（替代旧的硬编码 023/024/025）。"""
        if self.step2_data and str(patient_id) in self.step2_data:
            return {
                sid: {"num_superpixels": int(g.get("num_nodes", len(g.get("node_feat_init_slice", []))))}
                for sid, g in self.step2_data[str(patient_id)].items()
            }
        return {}


if __name__ == "__main__":
    print("ITE Attributor 加载成功")
    print("支持对 ITE（RMST 相对差）的 Integrated Gradients 归因")
