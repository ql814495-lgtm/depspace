"""C-SIDE population inference re-implemented with numpy (spacexr 2.2.1 get_de_pop, meta = FALSE), vectorised over genes,
so that the tumour-label-swap null can be enumerated. Checked against the package output before use."""
import numpy as np, pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

def est_tau(x, s, ok, n_iter=100, eps=1e-3):
    """x, s, ok: genes by units. Mirrors spacexr:::estimate_tau row by row."""
    k = ok.sum(1); tau = np.zeros(x.shape[0]); live = np.ones(x.shape[0], bool)
    for _ in range(n_iter):
        w = np.where(ok, 1 / (s ** 2 + tau[:, None] ** 2), 0.0); sw = w.sum(1)
        u = (np.where(ok, x, 0) * w).sum(1) / sw; Q = (np.where(ok, (x - u[:, None]) ** 2, 0) * w).sum(1)
        new = np.sqrt(np.maximum((Q - (k - 1)) / (sw - (w ** 2).sum(1) / sw), 0)); t2 = (new + tau) / 2
        done = np.abs(t2 - tau) < eps; tau = np.where(live, t2, tau); live &= ~done
        if not live.any(): break
    return tau

def pop(M, S, groups=None, min_rep=2, min_grp=2, smax=4.0):
    """M, S: genes by sections (nan where the fit did not converge). Returns z and the tested mask."""
    ok = np.isfinite(M) & np.isfinite(S) & (S < smax); x = np.where(ok, M, 0.0); s = np.where(ok, S, 1.0)
    if groups is None:
        tested = ok.sum(1) >= min_rep; x, s, ok = x[tested], s[tested], ok[tested]
        vt = s ** 2 + est_tau(x, s, ok)[:, None] ** 2; w = np.where(ok, 1 / vt, 0); var = 1 / w.sum(1); z = (x * w).sum(1) * var / np.sqrt(var)
    else:
        G = pd.factorize(np.asarray(groups))[0]; ng = G.max() + 1; D = np.eye(ng)[G]                       # sections by groups
        cnt = ok @ D; ok = ok & ((cnt >= min_rep) @ D.T > 0); used = (ok @ D) > 0
        tested = (ok.sum(1) >= min_rep) & (used.sum(1) >= min_grp); x, s, ok, used = x[tested], s[tested], ok[tested], used[tested]
        taus = np.full((x.shape[0], ng), np.nan)
        for g in range(ng):
            c = G == g; r = used[:, g]
            if r.any(): taus[r, g] = est_tau(x[r][:, c], s[r][:, c], ok[r][:, c])
        sig = np.nanmean(taus, 1); w = np.where(ok, 1 / (s ** 2 + sig[:, None] ** 2), 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            S2 = np.where(used, 1 / (w @ D), 1.0); E = np.where(used, ((x * w) @ D) * S2, 0.0)
        VT = est_tau(E, np.sqrt(S2), used)[:, None] ** 2 + S2; W = np.where(used, 1 / VT, 0); var = 1 / W.sum(1); z = (E * W).sum(1) * var / np.sqrt(var)
    return z, tested

def calls(z, alpha=0.05):
    p = 2 * norm.sf(np.abs(z)); q = multipletests(p, method="fdr_bh")[1]; return q < alpha, q

if __name__ == "__main__":
    import sys
    R = "F:/LUAD_DepMap/05_results/benchmark_v1/"; tag = sys.argv[1] if len(sys.argv) > 1 else "_test"
    M = pd.read_csv(R + f"cside/cside_section_logfc{tag}.csv", index_col=0); S = pd.read_csv(R + f"cside/cside_section_se{tag}.csv", index_col=0)
    sec = pd.read_csv(R + "sections.csv").set_index("section").tumour.reindex(M.columns)
    for nm, g in (("sections", None), ("tumour_groups", sec.values)):
        ref = pd.read_csv(R + f"cside/cside_population_{nm}{tag}.csv", index_col=0); ref = ref[ref.tau >= 0]
        z, t = pop(M.values, S.values, g); mine = pd.Series(z, M.index[t]); c, q = calls(z)
        both = ref.index.intersection(mine.index)
        print(nm, "package tested", len(ref), "mine", len(mine), "shared", len(both), "max |dz|", float(np.abs(ref.Z_est[both] - mine[both]).max()),
              "package q<0.05", int((ref.q_val < 0.05).sum()), "mine", int(c.sum()))
