"""MASAR, Margin-Aware Spectral Adaptation (paper Secs. 3-4, Algorithm 1).

Everything here is model-agnostic. A module is described by the compact SVD of the T expert updates,
U (T, d_out, r), sigma (T, r), V (T, d, r), and by the uncentered second moments Sigma_hat (T, d, d) of the tokens
that the frozen pretrained model feeds to this module on the calibration input of each task. All algebra runs in
float64.

    F_t(p)  = c_t(p) U_t diag(sigma_t^p) V_t^T,  c_t(p) = ||sigma_t|| / ||sigma_t^p||              Eq. (4)
    P_t(p)  = V_t diag(w_t(p)) V_t^T + eps I,    w_t,j = r sigma_t,j^2p / sum_i sigma_t,i^2p         Eq. (5)
    C_t(p)  = g N(Sigma_hat_t) + (1 - g) N(P_t(p)),  N(A) = d A / tr A,  g = 1/2                     Eq. (6)
    dW*     = (sum_t lambda_t F_t C_t) (sum_t C_t)^-1                                                Eq. (3)
    rho_t   = m_t / m0_t,  rho = geometric mean,  p = p_max max(0, 1 - 1/rho)                         Eqs. (8)-(9)
    lambda_t = nu kappa_t(p),  kappa_t = geometric mean over modules of kappa_tl(p)                   Eqs. (10)-(11)
"""

from __future__ import annotations

import math

import torch

P_MAX = 0.75  # ceiling of the exponent, Eq. (9)
NU = 0.5  # common factor of the scales, Eq. (10)
EPS = 0.01  # ridge of the weight input prior, Eq. (5)
G = 0.5  # weight of the image moment in the metric, Eq. (6)
F64 = torch.float64


def lora_svd(B: torch.Tensor, A: torch.Tensor):
    """(U, sigma, V) of a stack of LoRA updates B A, B (T, d_out, r), A (T, r, d), without forming them: two QR
    factorizations and the SVD of an r x r core, Eq. (1)."""
    Qb, Rb = torch.linalg.qr(B.to(F64))
    Qa, Ra = torch.linalg.qr(A.to(F64).transpose(1, 2))
    u, s, vh = torch.linalg.svd(Rb @ Ra.transpose(1, 2))
    return Qb @ u, s, Qa @ vh.transpose(1, 2)


def _per_expert(x, T: int) -> torch.Tensor:
    """a scalar or one value per expert, as a (T, 1) float64 column."""
    return torch.as_tensor(x, dtype=F64).reshape(-1, 1).expand(T, 1)


def target_singular_values(sigma: torch.Tensor, p) -> torch.Tensor:
    """singular values c_t(p) sigma_t^p of the flattened target F_t(p), Eq. (4); p is shared or per expert."""
    sp = sigma.pow(_per_expert(p, sigma.shape[0]))
    return sp * (sigma.norm(dim=1, keepdim=True) / sp.norm(dim=1, keepdim=True))


def normalize_trace(A: torch.Tensor) -> torch.Tensor:
    """N(A) = d A / tr A on the last two dimensions, Eq. (6)."""
    tr = torch.diagonal(A, dim1=-2, dim2=-1).sum(-1)
    return A * (A.shape[-1] / tr)[..., None, None]


def weight_prior(sigma: torch.Tensor, V: torch.Tensor, p, eps: float = EPS) -> torch.Tensor:
    """weight input prior P_t(p) (T, d, d), Eq. (5)."""
    s2p = sigma.pow(2 * _per_expert(p, sigma.shape[0]))
    w = sigma.shape[1] * s2p / s2p.sum(1, keepdim=True)
    eye = torch.eye(V.shape[1], dtype=F64, device=V.device)
    return (V * w[:, None, :]) @ V.transpose(1, 2) + eps * eye


def metric(sigma, V, Sigma_hat, p, eps: float = EPS, g: float = G, prior: str = "weights") -> torch.Tensor:
    """reconstruction metric C_t(p) (T, d, d), Eq. (6).

    prior: "weights" (paper), or "identity" for the ablation of Tab. 1 where N(P_t) is replaced by I."""
    if prior == "weights":
        P = normalize_trace(weight_prior(sigma, V, p, eps))
    elif prior == "identity":
        P = torch.eye(V.shape[1], dtype=F64, device=V.device).expand_as(Sigma_hat)
    else:
        raise ValueError(f"unknown prior {prior!r}")
    if g == 0:
        return P
    return g * normalize_trace(Sigma_hat.to(F64)) + (1 - g) * P


def image_only_metric(Sigma_hat: torch.Tensor, alpha: float = 0.9) -> torch.Tensor:
    """metric of the "image moment only" row of Tab. 1: Sigma_hat_t with its off-diagonal entries scaled by alpha, as
    the Gram matrices of RegMean (Eq. 2). The solve adds a ridge (see `reconstruct`)."""
    S = Sigma_hat.to(F64)
    return alpha * S + (1 - alpha) * torch.diag_embed(torch.diagonal(S, dim1=-2, dim2=-1))


def reconstruct(U, target_sv, V, C, lam, ridge: float = 0.0, solver: str = "cholesky"):
    """closed form dW* = (sum_t lambda_t F_t C_t)(sum_t C_t)^-1 of Eq. (3), with F_t = U_t diag(target_sv_t) V_t^T.
    Returns (L, R) with dW* = L R^T: L = [U_1 ... U_T] and R = H^-1 [C_1 V_1, ..., C_T V_T] diag(lambda_t sv_t), with
    H = sum_t C_t (C_t and H are symmetric), so dW* has rank at most T r (Supp. A.2). One Cholesky factorization of H;
    `ridge` adds ridge * mean diagonal * I to H (Tab. 1 image-only row); solver "pinv" uses the symmetric pseudoinverse
    of H instead (Supp. C.2, g = 1, where H can be singular)."""
    T, d_out, r = U.shape
    H = C.sum(0)
    if ridge:
        H = H + ridge * torch.diagonal(H).mean() * torch.eye(H.shape[0], dtype=F64, device=H.device)
    CV = (C @ V).transpose(0, 1).reshape(H.shape[0], T * r)
    if solver == "cholesky":
        HinvCV = torch.cholesky_solve(CV, torch.linalg.cholesky(H))
    elif solver == "pinv":
        eig, basis = torch.linalg.eigh(H)
        keep = eig > H.shape[0] * torch.finfo(F64).eps * eig[-1]
        HinvCV = basis[:, keep] @ ((basis[:, keep].T @ CV) / eig[keep][:, None])
    else:
        raise ValueError(f"unknown solver {solver!r}")
    scale = (target_sv * _per_expert(lam, T)).reshape(1, T * r)
    return U.transpose(0, 1).reshape(d_out, T * r), HinvCV * scale


def merge_module(U, sigma, V, Sigma_hat, p, lam, eps: float = EPS, g: float = G, p_prior=None, prior: str = "weights"):
    """(L, R) with dW* = L R^T for one module, Eqs. (3)-(6). p and lam are shared or per expert. p_prior, when given,
    flattens the prior with its own exponent (decoupling of Supp. C.1); otherwise the prior uses p."""
    C = metric(sigma, V, Sigma_hat, p if p_prior is None else p_prior, eps, g, prior)
    return reconstruct(U, target_singular_values(sigma, p), V, C, lam)


def log_kappa(sigma: torch.Tensor, V: torch.Tensor, Sigma_hat: torch.Tensor, p) -> torch.Tensor:
    """log kappa_tl(p) (T,) of one module, Eq. (11): response of the expert over that of its target on the tokens."""
    e = ((Sigma_hat.to(F64) @ V) * V).sum(1)  # e_t,j = v_t,j^T Sigma_hat_t v_t,j
    s2, s2p = sigma.pow(2), sigma.pow(2 * _per_expert(p, sigma.shape[0]))
    return 0.5 * (torch.log((s2 * e).sum(1) / s2.sum(1)) - torch.log((s2p * e).sum(1) / s2p.sum(1)))


def response_correction(factors: dict, moments: dict, p) -> torch.Tensor:
    """kappa_t(p) (T,): geometric mean of kappa_tl(p) over the modules."""
    logs = [log_kappa(factors[n][1], factors[n][2], moments[n], p) for n in factors]
    return torch.exp(torch.stack(logs).mean(0))


def top2_gap(scores) -> float:
    """margin of one task: s(1) - s(2), averaged over its calibration inputs. `scores` holds the scores of each input
    (any order, at least two each)."""
    gaps = [float(s[0] - s[1]) for s in (sorted(map(float, row), reverse=True) for row in scores)]
    return sum(gaps) / len(gaps)


def relative_margin(expert_scores, base_scores):
    """rho and the per-task rho_t of Eq. (8). expert_scores[t] / base_scores[t]: scores of expert t / of the pretrained
    model on the calibration inputs of task t, in the head of task t."""
    return rho_from_margins([top2_gap(e) for e in expert_scores], [top2_gap(b) for b in base_scores])


def rho_from_margins(m: list, m0: list):
    """rho and rho_t = m_t / m0_t (Eq. 8). A task without a margin (None) or with m0_t = 0 has no rho_t and is left
    out of the geometric mean (Supp. B.3, E.3). A zero expert margin gives rho_t = 0, hence rho = 0 and p = 0."""
    ratios = [None if a is None or b is None or b <= 0 else a / b for a, b in zip(m, m0)]
    kept = [r for r in ratios if r is not None]
    if not kept:
        raise ValueError("no task has a relative margin: rho is undefined")
    rho = 0.0 if min(kept) <= 0 else math.exp(sum(math.log(r) for r in kept) / len(kept))
    return rho, ratios


def flattening_exponent(rho: float, p_max: float = P_MAX) -> float:
    """p = p_max max(0, 1 - 1/rho), Eq. (9)."""
    return 0.0 if rho <= 0 else p_max * max(0.0, 1.0 - 1.0 / rho)


def masar(
    factors: dict, moments: dict, rho: float, p_max: float = P_MAX, nu: float = NU, eps: float = EPS, g: float = G
):
    """Algorithm 1 from rho. factors: module -> (U, sigma, V); moments: module -> Sigma_hat (T, d, d).
    Returns ({module: (L, R)}, p, kappa); the merged weights are W0 + L R^T."""
    p = flattening_exponent(rho, p_max)
    kappa = response_correction(factors, moments, p)
    lam = nu * kappa
    return {n: merge_module(*factors[n], moments[n], p, lam, eps, g) for n in factors}, p, kappa
