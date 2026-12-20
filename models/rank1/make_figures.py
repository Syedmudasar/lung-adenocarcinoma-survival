"""
Publication figures for the Rank 1 model.

Recomputes TCGA-LUAD predictions from the SAVED frozen model files (coefficients, scalers,
baseline hazard, tertile cutpoints), so this script also checks that the frozen model is
reusable on its own. GSE68465 curves use the leak-free out-of-fold file of seed 100.

Outputs (PNG 300 dpi + PDF) in outputs/rank1_results/figures/:
  fig_km_gse_oof      KM by training-fold tertiles, 95% CI, at-risk table, log-rank p, HR high vs low
  fig_km_tcga         same for TCGA-LUAD (frozen GSE68465 cutpoints), truncated at 60 months
  fig_calibration     3-year calibration: KM observed risk with 95% CI vs predicted, slope, histogram

Usage (from HCAF_Project):  TCGA=<tcga_matched.csv> python models/rank1/make_figures.py
"""
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.plotting import add_at_risk_counts
from lifelines.statistics import multivariate_logrank_test

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank1_core as rc

warnings.simplefilter("ignore")
RES = Path("outputs/rank1_results")
FM = RES / "frozen_model"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
COLORS = ["#0072B2", "#E69F00", "#D55E00"]          # Okabe-Ito: colour-blind safe
NAMES = ["Low risk", "Intermediate risk", "High risk"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def hr_high_vs_low(t, e, grp):
    m = np.isin(grp, [0, 2])
    d = pd.DataFrame({"T": t[m], "E": e[m], "high": (grp[m] == 2).astype(int)})
    s = CoxPHFitter().fit(d, "T", "E").summary.loc["high"]
    return s["exp(coef)"], s["exp(coef) lower 95%"], s["exp(coef) upper 95%"]


def km_figure(t, e, grp, title, tmax, step, name):
    p = multivariate_logrank_test(t, grp, e).p_value
    hr, lo, hi = hr_high_vs_low(t, e, grp)
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    fitters = []
    for k in range(3):
        m = grp == k
        kmf = KaplanMeierFitter(label=NAMES[k].replace(" risk", ""))
        kmf.fit(t[m], e[m])
        kmf.plot_survival_function(ax=ax, ci_show=True, ci_alpha=0.12, color=COLORS[k], lw=1.8,
                                   show_censors=True, censor_styles={"ms": 4, "marker": "|"},
                                   label=f"{NAMES[k]} (n={int(m.sum())}, events={int(e[m].sum())})")
        fitters.append(kmf)
    ax.set_xlim(0, tmax)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(np.arange(0, tmax + 1, step))
    ax.set_xlabel("Months since diagnosis")
    ax.set_ylabel("Overall survival probability")
    ax.set_title(title, fontsize=10.5)
    ax.text(0.98, 0.98, f"Log-rank p = {p:.1e}\nHR high vs low = {hr:.2f} ({lo:.2f}–{hi:.2f})",
            transform=ax.transAxes, fontsize=9, va="top", ha="right")
    h, l = ax.get_legend_handles_labels()
    keep = [i for i, x in enumerate(l) if "events=" in x]
    ax.legend([h[i] for i in keep], [l[i] for i in keep], loc="lower left", fontsize=8.5, frameon=False)
    add_at_risk_counts(*fitters, ax=ax, rows_to_show=["At risk"], xticks=list(np.arange(0, tmax + 1, step)))
    fig.tight_layout()
    save(fig, name)
    return {"logrank_p": float(p), "HR_high_vs_low": [float(hr), float(lo), float(hi)]}


def apply_frozen(TC, TC_G):
    spec = json.loads((FM / "model_spec.json").read_text())
    coef = pd.read_csv(FM / "coefficients.csv")
    genes = coef["feature"].tolist()[rc.NCLIN:]
    s = spec["scalers"]
    a = (TC["age"].fillna(s["age_fill"]) - s["age_mean"]) / s["age_sd"]
    Xc = np.column_stack([a, TC["female"], TC["pT"] == 2, TC["pT"] == 3, TC["pT"] == 4,
                          TC["pN"] == 1, TC["pN"] == 2]).astype(float)
    X = np.hstack([Xc, rc.within_cohort_z(TC_G[genes])])
    lp = X @ coef["beta_clin_plus_genes"].to_numpy()
    bh = pd.read_csv(FM / "baseline_hazard_full.csv")
    bh = (bh["time_months"].to_numpy(), bh["H0_clin_plus_genes"].to_numpy())
    return lp, bh, np.array(spec["risk_tertile_cutpoints"])


def calibration_figure(t, e, lp, bh, horizon, name, n_groups=5):
    pred = 1 - rc.surv_prob(bh, lp, horizon)[:, 0]
    cal = rc.calibration(t, e, lp, bh, horizon, n_groups)
    grp = pd.qcut(pred, n_groups, labels=False, duplicates="drop")
    rows = []
    for g in np.unique(grp):
        m = grp == g
        km = KaplanMeierFitter().fit(t[m], e[m])
        ci = km.confidence_interval_survival_function_
        sf = km.survival_function_at_times(horizon).iloc[0]
        idx = ci.index[ci.index <= horizon].max()
        lo_s, hi_s = ci.loc[idx].iloc[0], ci.loc[idx].iloc[1]
        rows.append((pred[m].mean(), 1 - sf, 1 - hi_s, 1 - lo_s, int(m.sum())))
    r = np.array(rows)
    lim = float(np.ceil(max(r[:, 0].max(), r[:, 3].max()) * 10 + 0.5) / 10)
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(5.0, 6.0), height_ratios=[4.2, 1], sharex=True)
    ax.plot([0, lim], [0, lim], ls="--", color="grey", lw=1, label="Perfect calibration")
    ax.errorbar(r[:, 0], r[:, 1], yerr=[r[:, 1] - r[:, 2], r[:, 3] - r[:, 1]], fmt="o", color="#0072B2",
                ecolor="#0072B2", capsize=3, lw=1.2, label=f"Risk quintiles (n≈{int(r[:, 4].mean())} each)")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_ylabel(f"Observed {int(horizon / 12)}-year risk (Kaplan–Meier)")
    ax.set_title(f"TCGA-LUAD, frozen model: calibration at {int(horizon / 12)} years", fontsize=10.5)
    ax.text(0.03, 0.97, f"Calibration slope {cal['slope']:.2f} ({cal['slope_ci95'][0]:.2f}–{cal['slope_ci95'][1]:.2f})\n"
                        f"Mean predicted {cal['mean_predicted_risk']:.3f} vs observed {cal['observed_risk_KM']:.3f}",
            transform=ax.transAxes, va="top", fontsize=8.5)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    axh.hist(pred, bins=np.linspace(0, lim, 25), color="#999999")
    axh.set_xlabel(f"Predicted {int(horizon / 12)}-year risk"); axh.set_ylabel("Patients")
    fig.tight_layout()
    save(fig, name)
    return {"slope": cal["slope"], "slope_ci95": cal["slope_ci95"],
            "mean_pred": cal["mean_predicted_risk"], "obs": cal["observed_risk_KM"]}


if __name__ == "__main__":
    out = {}
    # GSE68465, leak-free out-of-fold groups (seed 100)
    oof = pd.read_csv(RES / "cv_oof" / "oof_seed100.csv")
    out["gse_oof"] = km_figure(oof["time"].to_numpy(), oof["event"].to_numpy(), oof["risk_group_tertile"].to_numpy(),
                               "GSE68465: out-of-fold risk groups (cutpoints from training folds)", 120, 24, "fig_km_gse_oof")

    # TCGA-LUAD, frozen model re-applied from saved files
    coef_genes = pd.read_csv(FM / "coefficients.csv")["feature"].tolist()[rc.NCLIN:]
    TC, TC_G, _ = rc.load_tcga("outputs/tcga_luad_validation_clinical.csv", os.environ["TCGA"], coef_genes)
    lp, bh, cuts = apply_frozen(TC, TC_G)
    valid = TC["pT"].notna() & TC["pN"].notna() & (TC["time"] > 0) & TC["event"].notna()
    m = (valid & ~TC["stage4"]).to_numpy()
    t, e, lpm = TC["time"].to_numpy(float)[m], TC["event"].to_numpy(int)[m], lp[m]
    grp = rc.risk_groups(lpm, cuts)
    out["tcga_check_harrell_C"] = rc.harrell(t, e, lpm)
    out["tcga_km"] = km_figure(t, e, grp, "TCGA-LUAD: frozen model, risk groups from GSE68465 cutpoints",
                               60, 12, "fig_km_tcga")
    out["tcga_calibration"] = calibration_figure(t, e, lpm, bh, 36.0, "fig_calibration_tcga_36m")
    (FIG / "figure_stats.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))
    print("Figures saved to", FIG.resolve())
