import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
from jax import lax
from typing import Tuple
from dataclasses import dataclass
from functools import partial
from typing import Optional


Array = jax.Array

# ... keep everything else the same above ...
@dataclass(frozen=True)
class CBAParams:
    outer_iters: int = 100
    newton_iters: int = 20
    tol: float = 1e-8
    min_lambda: float = 1e-8
    max_lambda: float = 1e6
    damping: float = 0.5
    use_bits: bool = False

def _safe_normalize_prob(p: Array, eps: float = 1e-12) -> Array:
    p = jnp.maximum(p, eps)
    return p / jnp.sum(p)

def _w_from_r_lambda(
    d: Array,
    r: Array,
    lam: Array,
) -> Tuple[Array, Array]:
    """
    Returns:
        w   : shape (M, N)
        logZ: shape (M,)
    """
    log_r = jnp.log(r)
    logits = log_r[None, :] - lam * d
    logZ = jax.nn.logsumexp(logits, axis=1)
    w = jnp.exp(logits - logZ[:, None])
    return w, logZ

def _dist_and_var_under_w(
    p: Array,
    d: Array,
    w: Array,
) -> Tuple[Array, Array]:
    """
    Returns:
        mean distortion
        variance of distortion
    """
    # E[d | x]
    d_mean_x = jnp.sum(w * d, axis=1)
    # E[d^2 | x]
    d2_mean_x = jnp.sum(w * d**2, axis=1)

    mean = jnp.sum(p * d_mean_x)
    var = jnp.sum(p * (d2_mean_x - d_mean_x**2))
    return mean, var

def _rate_from_w_r(
    p: Array,
    w: Array,
    r: Array,
    use_bits: bool = False,
) -> Array:
    log_ratio = jnp.log(w) - jnp.log(r)[None, :]
    rate = jnp.sum(p[:, None] * w * log_ratio)
    if use_bits:
        rate = rate / jnp.log(2.0)
    return rate

def _safeguarded_newton_monotone(
    G,
    Gp,
    lam0: Array,
    increasing: bool,
    params: CBAParams,
) -> Array:
    lam = jnp.clip(lam0, params.min_lambda, params.max_lambda)

    def body(_, lam):
        g = G(lam)
        gp = Gp(lam)

        # Newton step
        step = g / (gp + 1e-12)
        lam_new = lam - step

        # Damping
        lam_new = params.damping * lam_new + (1 - params.damping) * lam

        # Enforce bounds
        lam_new = jnp.clip(lam_new, params.min_lambda, params.max_lambda)

        # Enforce monotonicity
        lam_new = jnp.where(
            increasing,
            jnp.maximum(lam_new, lam),
            jnp.minimum(lam_new, lam),
        )

        return lam_new

    lam = jax.lax.fori_loop(
        0,
        params.newton_iters,
        body,
        lam,
    )
    return lam


# -------------------------
# Constrained Blahut–Arimoto Algorithm 1 (RD)
# -------------------------
@partial(jax.jit, static_argnames=("params",))
def cba_rd_algo1(
    p: Array,
    d: Array,
    D_target: float,
    params: CBAParams = CBAParams(),
    r0: Optional[Array] = None,
    lam0: float = 1.0,
) -> Tuple[Array, Array, Array, Array, Array]:
    """
    Implements Algorithm 1 from the paper (RD version)
    Returns: rate, distortion, r, w, lam_history
    """
    p = _safe_normalize_prob(p)
    M, N = d.shape
    r = _safe_normalize_prob(jnp.ones((N,), dtype=d.dtype) / N if r0 is None else r0)
    lam = jnp.array(lam0, dtype=d.dtype)
    D_target = jnp.array(D_target, dtype=d.dtype)
    
    lam_hist = []

    for _ in range(params.outer_iters):
        # Compute w given r and current lambda
        w, _ = _w_from_r_lambda(d, r, lam)

        # Compute distortion and its variance under w
        dist, var = _dist_and_var_under_w(p, d, w)

        # Newton step to adjust lambda to meet distortion constraint
        def G(l):
            w_tmp, _ = _w_from_r_lambda(d, r, l)
            dist_tmp, _ = _dist_and_var_under_w(p, d, w_tmp)
            return dist_tmp - D_target

        def Gp(l):
            w_tmp, _ = _w_from_r_lambda(d, r, l)
            _, var_tmp = _dist_and_var_under_w(p, d, w_tmp)
            return -var_tmp

        lam = _safeguarded_newton_monotone(G, Gp, lam, increasing=False, params=params)
        lam_hist.append(lam)

        # Update reproduction distribution
        w, _ = _w_from_r_lambda(d, r, lam)
        r = _safe_normalize_prob(jnp.sum(p[:, None] * w, axis=0))

    w_final, _ = _w_from_r_lambda(d, r, lam)
    dist_final, _ = _dist_and_var_under_w(p, d, w_final)
    rate_final = _rate_from_w_r(p, w_final, r, use_bits=params.use_bits)
    lam_hist = jnp.array(lam_hist)

    return rate_final, dist_final, r, w_final, lam_hist

# -------------------------
# Constrained Blahut–Arimoto Algorithm 1 (DR)
# -------------------------
@partial(jax.jit, static_argnames=("params",))
def cba_dr_algo1(
    p: Array,
    d: Array,
    R_target: float,
    params: CBAParams = CBAParams(),
    r0: Optional[Array] = None,
    lam0: float = 1.0,
) -> Tuple[Array, Array, Array, Array, Array]:
    """
    Implements Algorithm 1 from the paper (DR version)
    Returns: distortion, rate, r, w, lam_history
    """
    p = _safe_normalize_prob(p)
    M, N = d.shape
    r = _safe_normalize_prob(jnp.ones((N,), dtype=d.dtype) / N if r0 is None else r0)
    lam = jnp.array(lam0, dtype=d.dtype)
    lam_hist = []

    for _ in range(params.outer_iters):
        # Compute w given r and current lambda
        w, logZ = _w_from_r_lambda(d, r, lam)

        # Compute distortion and variance under w
        dist, var = _dist_and_var_under_w(p, d, w)

        # Newton step to adjust lambda to meet rate constraint
        def G(l):
            w_tmp, logZ_tmp = _w_from_r_lambda(d, r, l)
            dist_tmp, _ = _dist_and_var_under_w(p, d, w_tmp)
            term1 = -jnp.sum(p * logZ_tmp)
            return term1 - l * dist_tmp - R_target

        def Gp(l):
            w_tmp, _ = _w_from_r_lambda(d, r, l)
            _, var_tmp = _dist_and_var_under_w(p, d, w_tmp)
            return -l * var_tmp

        lam = _safeguarded_newton_monotone(G, Gp, lam, increasing=True, params=params)
        lam_hist.append(lam)

        # Update reproduction distribution
        w, _ = _w_from_r_lambda(d, r, lam)
        r = _safe_normalize_prob(jnp.sum(p[:, None] * w, axis=0))

    w_final, _ = _w_from_r_lambda(d, r, lam)
    dist_final, _ = _dist_and_var_under_w(p, d, w_final)
    rate_final = _rate_from_w_r(p, w_final, r, use_bits=params.use_bits)
    lam_hist = jnp.array(lam_hist)

    return dist_final, rate_final, r, w_final, lam_hist


def plot_lambda_history(lam_hist, title="Lambda over CBA outer iterations"):
    lam_hist_np = jax.device_get(lam_hist)  # move to host for matplotlib
    plt.figure()
    plt.plot(lam_hist_np)
    plt.xlabel("Outer iteration")
    plt.ylabel("lambda")
    plt.title(title)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    key = jax.random.PRNGKey(0)

    # Source and reproduction symbols
    M, N = 50, 50
    p = jnp.ones((M,)) / M
    x = jnp.linspace(-2.0, 2.0, M)[:, None]
    y = jnp.linspace(-2.0, 2.0, N)[None, :]
    d = (x - y) ** 2  # squared error

    params = CBAParams(outer_iters=100, newton_iters=20, use_bits=True)

    # -------------------------
    # 1) λ-sweep RD curve
    # -------------------------
    lams = jnp.logspace(-2, 2, 50)
    Rs_lambda = []
    Ds_lambda = []
    r = None
    lam0 = 1.0

    for lam in lams:
        R, D, r, w, lam_hist = cba_rd_algo1(p, d, D_target=0.0, params=params, r0=r, lam0=float(lam))
        Rs_lambda.append(float(R))
        Ds_lambda.append(float(D))
        print(lam_hist[-1])
        lam0 = float(lam_hist[-1])

    Rs_lambda = jnp.array(Rs_lambda)
    Ds_lambda = jnp.array(Ds_lambda)

    # -------------------------
    # 2) D_target sweep RD curve
    # -------------------------
    D_targets = jnp.linspace(0.05, 1.0, 20)
    Rs_Dtarget = []
    Ds_Dtarget = []
    r = None
    lam0 = 1.0

    for D_t in D_targets:
        R, D, r, w, lam_hist = cba_rd_algo1(p, d, D_target=float(D_t), params=params, r0=r, lam0=lam0)
        Rs_Dtarget.append(float(R))
        Ds_Dtarget.append(float(D))
        print(lam_hist[-1])
        lam0 = float(lam_hist[-1])

    Rs_Dtarget = jnp.array(Rs_Dtarget)
    Ds_Dtarget = jnp.array(Ds_Dtarget)

    # -------------------------
    # Plot combined RD curves
    # -------------------------
    plt.figure(figsize=(6, 4))
    plt.plot(Ds_lambda, Rs_lambda, marker="o", label="λ sweep")
    plt.plot(Ds_Dtarget, Rs_Dtarget, marker="x", label="D_target sweep")
    plt.xlabel("Distortion D")
    plt.ylabel("Rate R (bits)")
    plt.title("RD Curves: λ sweep vs D_target sweep")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
