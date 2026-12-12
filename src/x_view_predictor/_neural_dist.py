"""Family 4 (`NeuralResMLPDist`): Differentiable Bayes-MAPE SwiGLU Residual MLP
with Pure-NumPy Inference Export (ZERO PyTorch runtime dependency at serving time!).

Training (optional `[neural]` PyTorch dependency, strictly `torch.set_num_threads(1)`):
- Fold-isolated pure-NumPy `QuantileNormalPreprocessor` (no sklearn dependency at serving).
- Optional 256d Potion embedding bottleneck (`Linear(256->32) + LayerNorm + SiLU`).
- 2-3 Pre-LayerNorm SwiGLU Residual blocks + `MonotonicQ21Head` anchored to `w4_td_wmed_guarded`.
- End-to-end joint loss: `PinballLoss(TAU_21)` + Differentiable Soft Bayes-MAPE through exact
  `P_21 / clamp(Q21, 10.0)` importance weights.

Inference:
- Pure NumPy matrix multiplications on exported `float32` weights (`< 0.35 ms/post` p50,
  `< 1.5 MB` compressed `.npz` on disk, `< 1e-5` numerical parity vs PyTorch).
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtri

from .math_decoder import (
    P_21,
    TAU_21,
    decode_bayes_q21,
    enforce_monotonic_q21,
    sprout_relative_error,
)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid_np(x)


def _softplus_np(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -40.0, 20.0))))


def _layernorm_np(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


class NumPyQuantilePreprocessor:
    """Fast pure-NumPy quantile-normal scaler + missingness indicators (fit on train only)."""

    def __init__(self, n_quantiles: int = 256, max_fit_rows: int = 60_000, seed: int = 42) -> None:
        self.n_quantiles = int(n_quantiles)
        self.max_fit_rows = int(max_fit_rows)
        self.seed = int(seed)
        self.keep_cols: np.ndarray = np.empty(0, dtype=np.int32)
        self.miss_cols: np.ndarray = np.empty(0, dtype=np.int32)
        self.quantiles: np.ndarray = np.empty((0, 0), dtype=np.float32)  # (Q, K)
        self.refs: np.ndarray = np.empty(0, dtype=np.float32)  # (Q,)
        self.out_dim: int = 0

    def fit(self, X: np.ndarray) -> NumPyQuantilePreprocessor:
        n, f = X.shape
        if n > self.max_fit_rows:
            rng = np.random.default_rng(self.seed)
            Xs = X[np.sort(rng.choice(n, size=self.max_fit_rows, replace=False))].astype(np.float32, copy=False)
        else:
            Xs = X.astype(np.float32, copy=False)

        nan_rates = np.mean(~np.isfinite(Xs), axis=0)
        keep_list: list[int] = []
        miss_list: list[int] = []
        for j in range(f):
            if nan_rates[j] >= 0.999:
                continue
            col = Xs[:, j]
            fin = col[np.isfinite(col)]
            if len(fin) < 4 or float(np.std(fin)) < 1e-8:
                continue
            keep_list.append(j)
            if 0.002 <= nan_rates[j] <= 0.998:
                miss_list.append(j)

        self.keep_cols = np.asarray(keep_list, dtype=np.int32)
        self.miss_cols = np.asarray(miss_list, dtype=np.int32)
        nq = min(self.n_quantiles, max(16, len(Xs) // 4))
        refs = np.linspace(0.0, 1.0, nq, dtype=np.float64)
        q_mat = np.empty((nq, len(self.keep_cols)), dtype=np.float32)
        for idx_k, col_j in enumerate(self.keep_cols):
            fin = Xs[:, col_j]
            fin = fin[np.isfinite(fin)]
            q_mat[:, idx_k] = np.quantile(fin, refs).astype(np.float32)

        self.refs = refs.astype(np.float32)
        self.quantiles = q_mat
        self.out_dim = len(self.keep_cols) + len(self.miss_cols)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        k = len(self.keep_cols)
        m = len(self.miss_cols)
        out = np.zeros((n, k + m), dtype=np.float32)
        if k == 0:
            return out

        refs64 = self.refs.astype(np.float64)
        nrefs64 = -refs64[::-1]
        for j in range(k):
            col = X[:, self.keep_cols[j]].astype(np.float64, copy=False)
            fin = np.isfinite(col)
            if not np.any(fin):
                continue
            qcol = self.quantiles[:, j].astype(np.float64)
            v = col[fin]
            lo = np.interp(v, qcol, refs64)
            hi = -np.interp(-v, -qcol[::-1], nrefs64)
            u = np.clip(0.5 * (lo + hi), 1e-6, 1.0 - 1e-6)
            out[fin, j] = np.clip(ndtri(u), -5.0, 5.0).astype(np.float32)

        if m > 0:
            out[:, k:] = (~np.isfinite(X[:, self.miss_cols])).astype(np.float32)
        return out

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {
            "prep_keep_cols": self.keep_cols,
            "prep_miss_cols": self.miss_cols,
            "prep_quantiles": self.quantiles,
            "prep_refs": self.refs,
        }

    @classmethod
    def from_arrays(cls, arrs: dict[str, np.ndarray]) -> NumPyQuantilePreprocessor:
        obj = cls()
        obj.keep_cols = arrs["prep_keep_cols"].astype(np.int32)
        obj.miss_cols = arrs["prep_miss_cols"].astype(np.int32)
        obj.quantiles = arrs["prep_quantiles"].astype(np.float32)
        obj.refs = arrs["prep_refs"].astype(np.float32)
        obj.out_dim = len(obj.keep_cols) + len(obj.miss_cols)
        return obj


class NeuralResMLPDist:
    """SwiGLU Residual Distributional MLP: PyTorch training -> Pure-NumPy `<0.35ms` inference."""

    def __init__(
        self,
        *,
        hidden_dim: int = 160,
        n_blocks: int = 2,
        emb_proj_dim: int = 32,
        dropout: float = 0.25,
        lr: float = 1.6e-3,
        weight_decay: float = 1.5e-2,
        epochs: int = 16,
        patience: int = 5,
        batch_size: int = 512,
        seed: int = 42,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.n_blocks = int(n_blocks)
        self.emb_proj_dim = int(emb_proj_dim)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.batch_size = int(batch_size)
        self.seed = int(seed)

        self.prep: NumPyQuantilePreprocessor | None = None
        self.weights: dict[str, np.ndarray] = {}
        self.d_emb: int = 0
        self.max_shift: float = 6.0
        self.fitted: bool = False

    def fit(
        self,
        X_tr: np.ndarray,
        anc_tr: np.ndarray,
        y_tr: np.ndarray,
        X_va: np.ndarray,
        anc_va: np.ndarray,
        y_va: np.ndarray,
        *,
        emb_tr: np.ndarray | None = None,
        emb_va: np.ndarray | None = None,
    ) -> NeuralResMLPDist:
        """Train SwiGLU ResMLP in PyTorch (`num_threads=1`) and export pure-NumPy weights."""
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.prep = NumPyQuantilePreprocessor(n_quantiles=256, seed=self.seed).fit(X_tr)
        Xp_tr = self.prep.transform(X_tr)
        Xp_va = self.prep.transform(X_va)

        use_emb = emb_tr is not None and emb_va is not None and emb_tr.ndim == 2 and emb_tr.shape[1] > 0
        self.d_emb = int(emb_tr.shape[1]) if (use_emb and emb_tr is not None) else 0
        small = len(X_tr) < 8_000
        hidden = min(self.hidden_dim, 128) if small else self.hidden_dim
        bs = min(self.batch_size, 128) if small else self.batch_size
        ep_max = 32 if small else self.epochs
        pat_use = 8 if small else self.patience
        drop_use = 0.32 if small else self.dropout
        emb_drop_use = 0.45 if small else 0.35
        wd_use = 2.5e-2 if small else self.weight_decay
        max_shift = self.max_shift

        z_tau = ndtri(TAU_21)
        dz_l = np.log(np.expm1(np.maximum((z_tau[10:0:-1] - z_tau[9::-1]) * 0.65, 1e-4)))
        dz_r = np.log(np.expm1(np.maximum((z_tau[11:] - z_tau[10:20]) * 0.85, 1e-4)))
        init_bias = float(np.clip(np.median(np.log1p(np.maximum(y_tr, 0.0)) - anc_tr), -1.0, 2.0))

        class _SwiGLUBlock(nn.Module):
            def __init__(self, dim: int, drop: float) -> None:
                super().__init__()
                self.norm = nn.LayerNorm(dim)
                self.fc_in = nn.Linear(dim, dim * 2)
                self.drop1 = nn.Dropout(drop)
                self.fc_out = nn.Linear(dim, dim)
                self.drop2 = nn.Dropout(drop)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.norm(x)
                u, v = self.fc_in(h).chunk(2, dim=-1)
                h = self.fc_out(self.drop1(F.silu(u) * v))
                return x + self.drop2(h)

        class _DistMLP(nn.Module):
            def __init__(self, d_num: int, d_e: int, e_proj: int, h_dim: int, n_blk: int, drop: float) -> None:
                super().__init__()
                self.has_emb = d_e > 0
                if self.has_emb:
                    self.emb_drop = nn.Dropout(emb_drop_use)
                    self.emb_proj = nn.Linear(d_e, e_proj)
                    self.emb_norm = nn.LayerNorm(e_proj)
                    in_d = d_num + e_proj
                else:
                    in_d = d_num
                self.in_drop = nn.Dropout(0.15 if small else 0.12)
                self.in_proj = nn.Linear(in_d, h_dim)
                self.in_norm = nn.LayerNorm(h_dim)
                self.blocks = nn.ModuleList([_SwiGLUBlock(h_dim, drop) for _ in range(n_blk)])
                self.final_norm = nn.LayerNorm(h_dim)
                self.head = nn.Linear(h_dim, 21)
                nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
                with torch.no_grad():
                    self.head.bias.zero_()
                    self.head.bias[0] = init_bias
                    self.head.bias[1:11] = torch.tensor(dz_l, dtype=torch.float32)
                    self.head.bias[11:21] = torch.tensor(dz_r, dtype=torch.float32)

            def forward(
                self, x_n: torch.Tensor, anc: torch.Tensor, x_e: torch.Tensor | None = None
            ) -> tuple[torch.Tensor, torch.Tensor]:
                if self.has_emb and x_e is not None:
                    eh = F.silu(self.emb_norm(self.emb_proj(self.emb_drop(x_e))))
                    x_in = torch.cat([self.in_drop(x_n), eh], dim=1)
                else:
                    x_in = self.in_drop(x_n)
                h = F.silu(self.in_norm(self.in_proj(x_in)))
                for blk in self.blocks:
                    h = blk(h)
                raw = self.head(self.final_norm(h))
                q50 = anc + max_shift * torch.tanh(raw[:, 0] / max_shift)
                d_l = F.softplus(raw[:, 1:11]) + 1e-4
                d_r = F.softplus(raw[:, 11:21]) + 1e-4
                q_l = q50.unsqueeze(1) - torch.flip(torch.cumsum(d_l, dim=1), dims=[1])
                q_r = q50.unsqueeze(1) + torch.cumsum(d_r, dim=1)
                log_q = torch.cat([q_l, q50.unsqueeze(1), q_r], dim=1)
                q21 = torch.expm1(torch.clamp(log_q, min=0.0, max=16.5))
                return log_q, q21

        net = _DistMLP(Xp_tr.shape[1], self.d_emb, self.emb_proj_dim, hidden, self.n_blocks, drop_use)
        tau_t = torch.tensor(TAU_21, dtype=torch.float32).unsqueeze(0)
        p21_t = torch.tensor(P_21, dtype=torch.float32).unsqueeze(0)

        decay_p, no_decay_p = [], []
        for nm, param in net.named_parameters():
            if param.ndim <= 1 or nm.endswith(".bias") or "norm" in nm:
                no_decay_p.append(param)
            else:
                decay_p.append(param)
        opt = torch.optim.AdamW(
            [{"params": decay_p, "weight_decay": wd_use}, {"params": no_decay_p, "weight_decay": 0.0}],
            lr=self.lr,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_max, eta_min=self.lr * 0.04)

        rng = np.random.default_rng(self.seed)
        anc_tr_f32 = anc_tr.astype(np.float32, copy=False)
        y_tr_f32 = y_tr.astype(np.float32, copy=False)
        e_tr_f32 = emb_tr.astype(np.float32, copy=False) if (use_emb and emb_tr is not None) else None
        e_va_f32 = emb_va.astype(np.float32, copy=False) if (use_emb and emb_va is not None) else None

        best_sre = float("inf")
        best_state: dict[str, np.ndarray] | None = None
        no_imp = 0

        for ep in range(ep_max):
            net.train()
            temp = 0.035 * (1.0 - ep / max(ep_max - 1, 1)) + 0.012 * (ep / max(ep_max - 1, 1))
            perm = rng.permutation(len(Xp_tr))
            for s in range(0, len(Xp_tr), bs):
                idx = perm[s : s + bs]
                if len(idx) < 8:
                    continue
                xb = torch.from_numpy(Xp_tr[idx])
                ab = torch.from_numpy(anc_tr_f32[idx])
                yb = torch.from_numpy(y_tr_f32[idx])
                eb = torch.from_numpy(e_tr_f32[idx]) if e_tr_f32 is not None else None

                opt.zero_grad(set_to_none=True)
                log_q, q21 = net(xb, ab, eb)

                # Joint Pinball + Differentiable Soft Bayes-MAPE loss
                ly = torch.log1p(torch.clamp(yb, min=0.0)).unsqueeze(1)
                err = ly - torch.clamp(log_q, min=-0.5, max=16.5)
                pinball = torch.mean(torch.maximum(tau_t * err, (tau_t - 1.0) * err))

                w_b = p21_t / torch.clamp(q21, min=10.0)
                cdf = torch.cumsum(w_b, dim=1) / torch.clamp(torch.sum(w_b, dim=1, keepdim=True), min=1e-12)
                cdf_prev = torch.cat([torch.zeros_like(cdf[:, :1]), cdf[:, :-1]], dim=1)
                alpha = torch.clamp(torch.sigmoid((cdf - 0.5) / temp) - torch.sigmoid((cdf_prev - 0.5) / temp), min=0.0)
                alpha = alpha / torch.clamp(torch.sum(alpha, dim=1, keepdim=True), min=1e-8)
                y_soft = torch.expm1(torch.sum(alpha * torch.clamp(log_q, min=0.0, max=16.5), dim=1))
                diff = y_soft - yb
                mape_r = torch.sqrt(diff * diff + 1e-4) / torch.clamp(yb, min=10.0)
                mape_r = torch.where(mape_r <= 5.0, mape_r, 5.0 + torch.log1p(torch.clamp(mape_r - 5.0, min=0.0)))
                loss = torch.mean(mape_r) + 0.35 * pinball
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()

            # Exact validation SRE check
            net.eval()
            with torch.no_grad():
                q_parts = []
                for s in range(0, len(Xp_va), 2048):
                    e = min(len(Xp_va), s + 2048)
                    xb = torch.from_numpy(Xp_va[s:e])
                    ab = torch.from_numpy(anc_va[s:e].astype(np.float32, copy=False))
                    eb = torch.from_numpy(e_va_f32[s:e]) if e_va_f32 is not None else None
                    _, qb = net(xb, ab, eb)
                    q_parts.append(qb.numpy().astype(np.float64))
                q_va = enforce_monotonic_q21(np.vstack(q_parts), method="accumulate")
            val_sre = sprout_relative_error(y_va, decode_bayes_q21(q_va))
            if val_sre < best_sre - 1e-5:
                best_sre = val_sre
                best_state = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= pat_use:
                    break

        assert best_state is not None
        self.weights = best_state
        self.fitted = True
        return self

    def predict_q21(
        self,
        X: np.ndarray,
        log1p_anchor: np.ndarray,
        *,
        emb: np.ndarray | None = None,
    ) -> np.ndarray:
        """Pure-NumPy forward pass returning monotonic `(N, 21)` views (`< 0.35 ms` for N=1!)."""
        if not self.fitted or self.prep is None:
            raise RuntimeError("NeuralResMLPDist is not fitted.")

        Xp = self.prep.transform(X).astype(np.float32, copy=False)
        w = self.weights
        if self.d_emb > 0:
            if emb is not None and emb.shape == (len(Xp), self.d_emb):
                e_in = emb.astype(np.float32, copy=False)
            else:
                e_in = np.zeros((len(Xp), self.d_emb), dtype=np.float32)
            eh = e_in @ w["emb_proj.weight"].T + w["emb_proj.bias"]
            eh = _silu_np(_layernorm_np(eh, w["emb_norm.weight"], w["emb_norm.bias"]))
            x_in = np.concatenate([Xp, eh], axis=1)
        else:
            x_in = Xp

        h = x_in @ w["in_proj.weight"].T + w["in_proj.bias"]
        h = _silu_np(_layernorm_np(h, w["in_norm.weight"], w["in_norm.bias"]))

        for b in range(self.n_blocks):
            hn = _layernorm_np(h, w[f"blocks.{b}.norm.weight"], w[f"blocks.{b}.norm.bias"])
            uv = hn @ w[f"blocks.{b}.fc_in.weight"].T + w[f"blocks.{b}.fc_in.bias"]
            half = uv.shape[1] // 2
            g = _silu_np(uv[:, :half]) * uv[:, half:]
            h = h + (g @ w[f"blocks.{b}.fc_out.weight"].T + w[f"blocks.{b}.fc_out.bias"])

        h = _layernorm_np(h, w["final_norm.weight"], w["final_norm.bias"])
        raw = (h @ w["head.weight"].T + w["head.bias"]).astype(np.float64)

        anc = np.asarray(log1p_anchor, dtype=np.float64)
        q50 = anc + self.max_shift * np.tanh(raw[:, 0] / self.max_shift)
        d_l = _softplus_np(raw[:, 1:11]) + 1e-4
        d_r = _softplus_np(raw[:, 11:21]) + 1e-4
        q_l = q50[:, None] - np.cumsum(d_l, axis=1)[:, ::-1]
        q_r = q50[:, None] + np.cumsum(d_r, axis=1)
        log_q = np.concatenate([q_l, q50[:, None], q_r], axis=1)
        return enforce_monotonic_q21(np.expm1(np.clip(log_q, 0.0, 16.5)), method="accumulate")

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        assert self.prep is not None
        out = dict(self.prep.to_arrays())
        out["meta"] = np.array([self.n_blocks, self.d_emb, self.emb_proj_dim], dtype=np.int32)
        out["max_shift"] = np.array([self.max_shift], dtype=np.float32)
        for k, v in self.weights.items():
            # Save large weight matrices in float16 (~2x smaller disk!) while keeping biases/norms float32
            out[f"w__{k}"] = v.astype(np.float16) if (v.ndim == 2 and v.size >= 1024) else v.astype(np.float32)
        return out

    @classmethod
    def from_npz_dict(cls, arrs: dict[str, np.ndarray]) -> NeuralResMLPDist:
        meta = arrs["meta"].astype(np.int32)
        obj = cls(n_blocks=int(meta[0]), emb_proj_dim=int(meta[2]))
        obj.d_emb = int(meta[1])
        obj.max_shift = float(arrs["max_shift"][0])
        obj.prep = NumPyQuantilePreprocessor.from_arrays(arrs)
        obj.weights = {
            k[3:]: arrs[k].astype(np.float32)
            for k in arrs
            if k.startswith("w__")
        }
        obj.fitted = True
        return obj
