"""Figures for the revised manuscript and Supplementary Material (all from results/*.json[l])."""
import json, sys, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
R = HERE / "results"
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
S = json.load(open(R / "summary.json"))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150})
COL = {"EC0": "#f0a070", "EC1": "#d9622b", "M1": "#8a8a8a", "P0": "#d9a21b", "P1": "#b8860b", "E0": "#e57373", "E1": "#a52a2a", "M3": "#2b7bba",
       "BG": "#5fae7f", "BO": "#2e7d4f", "AC": "#7b5ea7", "AD": "#c27ba0", "AE": "#8c564b"}
LAB = {"EC0": "EC0 compact", "EC1": "EC1 compact+caution", "M1": "M1 crisp", "P0": "P0 pignistic", "P1": "P1 pignistic+caution", "E0": "E0 evidential", "E1": "E1 EBS-RL",
       "M3": "M3 myopic", "BG": "BG Bayes (generic)", "BO": "BO Bayes (oracle)", "AC": "Abl. C singleton",
       "AD": "Abl. D memoryless", "AE": "Abl. E ext. conflict"}


def fig_main():
    models = ["M1", "P0", "P1", "E0", "E1", "EC0", "EC1", "M3", "BG", "BO"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.3), sharey=False)
    for ax, sc in zip(axes, "ABCD"):
        ys, es, cs, ls = [], [], [], []
        for i, m in enumerate(models):
            v = S["main"].get(f"{sc}|{m}")
            if not v:
                continue
            mu, h = v["ret"]
            ax.errorbar(mu, len(models) - i, xerr=h, fmt="o", color=COL[m], ms=5, capsize=2.5, lw=1.4)
        ax.set_yticks([len(models) - i for i in range(len(models))])
        ax.set_yticklabels([LAB[m] for m in models] if sc == "A" else [""] * len(models), fontsize=8)
        ax.set_title(f"Scenario {sc}", fontsize=9)
        ax.set_xlabel("External return")
        if sc != "A":
            ax.tick_params(labelleft=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_main_returns.png", dpi=300)
    plt.close(fig)


def fig_cells():
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    models = ["P1", "E0", "E1", "M3"]
    for ax, sc in zip(axes, "BCD"):
        x = np.arange(4)
        w = 0.19
        names = ["low ign.,\nlow-sev. state", "high ign.,\nlow-sev. state", "low ign.,\nhigh-sev. state", "high ign.,\nhigh-sev. state"]
        keys = ["i0r0", "i1r0", "i0r1", "i1r1"]
        for j, m in enumerate(models):
            v = S["main"].get(f"{sc}|{m}")
            if not v:
                continue
            mu = [v["cells"].get(k, [np.nan])[0] for k in keys]
            hh = [v["cells"].get(k, [np.nan, 0])[1] if len(v["cells"].get(k, [])) > 1 else 0 for k in keys]
            ax.bar(x + (j - 1.5) * w, mu, w, yerr=hh, color=COL[m], label=LAB[m], capsize=2, error_kw={"lw": 0.8})
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=7)
        ax.set_title(f"Scenario {sc}", fontsize=9)
    axes[0].set_ylabel("Mean commitment level")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_commitment_cells.png", dpi=300)
    plt.close(fig)


def fig_replay():
    d = json.load(open(R / "replay.json"))
    path = [0] * 6 + [1] * 5 + [2] * 13 + [1] * 9 + [0] * 7
    t = np.arange(40)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 5.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.2]})
    for m in ["M1", "P1", "E1", "M3", "BG", "BO"]:
        if m not in d:
            continue
        mu = np.array(d[m]["commit_mean"])
        sd = np.array(d[m]["commit_sd"])
        a1.plot(t, mu, color=COL[m], lw=1.8, label=LAB[m], ls="--" if m in ("BG", "BO") else "-")
        if m in ("E1",):
            a1.fill_between(t, mu - sd, mu + sd, color=COL[m], alpha=0.15, lw=0)
    for a in (a1, a2):
        a.axvspan(15, 24.5, color="0.85", alpha=0.6, lw=0)
    a1.set_ylabel("Mean commitment level")
    a1.legend(fontsize=7, ncol=2, frameon=False, loc="upper left")
    a1.set_ylim(-0.02, 1.02)
    a2.step(t, path, where="mid", color="#5b3a8c", lw=2, label="True severity index (scripted)")
    a2.set_ylabel("True state index")
    a2.set_yticks([0, 1, 2, 3])
    a2.set_xlabel("Epoch")
    a3 = a2.twinx()
    a3.spines["right"].set_visible(True)
    if "E1" in d:
        a3.plot(t, d["E1"]["ign"], color=COL["E1"], lw=1.5, label="E1 ignorance $m_t(\\Theta)$")
        a3.plot(t, d["E1"]["kappa"], color="#e08a2e", lw=1.2, ls=":", label="E1 conflict $\\kappa_t$")
    a3.set_ylabel("E1 ignorance / conflict")
    a3.grid(False)
    h1, l1 = a2.get_legend_handles_labels()
    h2, l2 = a3.get_legend_handles_labels()
    a2.legend(h1 + h2, l1 + l2, fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_replay.png", dpi=300)
    plt.close(fig)


def fig_factorial_diagram():
    fig, ax = plt.subplots(figsize=(7.6, 3.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")

    def box(x, y, w, h, txt, fc="#f1f3f5", ec="#5a6b7b", fs=8, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.3))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")

    ax.text(2.35, 4.75, "Policy input", ha="center", fontsize=8.5, style="italic", color="0.3")
    ax.text(0.35, 3.15, "no caution\n($\\lambda_4=0$)", ha="center", va="center", fontsize=7.5, color="0.3", rotation=90)
    ax.text(0.35, 1.45, "caution\n($\\lambda_4=0.5$)", ha="center", va="center", fontsize=7.5, color="0.3", rotation=90)
    ax.text(1.55, 4.3, "pignistic vector", ha="center", fontsize=8)
    ax.text(3.45, 4.3, "evidential $(m_t,\\kappa_t)$", ha="center", fontsize=8)
    box(0.8, 2.65, 1.5, 1.2, "P0", fc="#faf1d6")
    box(2.7, 2.65, 1.5, 1.2, "E0", fc="#f6d9d9")
    box(0.8, 0.95, 1.5, 1.2, "P1\n(Ablation B)", fc="#faf1d6")
    box(2.7, 0.95, 1.5, 1.2, "E1 = EBS-RL", fc="#f4c7c7", ec="#a52a2a", bold=True)
    ax.annotate("", xy=(2.7, 3.25), xytext=(2.3, 3.25), arrowprops=dict(arrowstyle="->", color="#6a3d9a", lw=1.6))
    ax.annotate("", xy=(2.7, 1.55), xytext=(2.3, 1.55), arrowprops=dict(arrowstyle="->", color="#6a3d9a", lw=1.6))
    ax.annotate("", xy=(1.55, 2.15), xytext=(1.55, 2.65), arrowprops=dict(arrowstyle="->", color="#a52a2a", lw=1.6))
    ax.annotate("", xy=(3.45, 2.15), xytext=(3.45, 2.65), arrowprops=dict(arrowstyle="->", color="#a52a2a", lw=1.6))
    ax.text(2.5, 3.95, "representation effect", ha="center", fontsize=7, color="#6a3d9a", style="italic")
    ax.text(2.5, 2.4, "caution effect", ha="center", va="center", fontsize=7, color="#a52a2a", style="italic")
    # reference models
    ax.text(7.6, 4.75, "Reference policies", ha="center", fontsize=8.5, style="italic", color="0.3")
    box(5.7, 3.7, 3.8, 0.7, "M1 crisp MAP state (no caution)")
    box(5.7, 2.9, 3.8, 0.7, "M3 evidential, myopic ($\\gamma=0$)", fc="#dbe9f6", ec="#2b7bba")
    box(5.7, 2.1, 3.8, 0.7, "BG Bayes filter, generic likelihood", fc="#e1f1e8", ec="#3a8a5a")
    box(5.7, 1.3, 3.8, 0.7, "BO Bayes filter, oracle likelihood", fc="#cfe8d9", ec="#2e7d4f")
    ax.text(7.6, 0.6, "All policies: same environment, shared random\nnumbers, tabular Q-learning, same budget", ha="center", fontsize=7, color="0.35")
    fig.savefig(OUT / "fig_factorial_design.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- supplement figures
def _sweep(tagfmt, values, scen, models, key="ret"):
    out = {}
    for m in models:
        mu, h = [], []
        for v in values:
            rec = S["sweeps"].get(f"{tagfmt}{v}|{scen}|{m}")
            mu.append(rec[key][0] if rec else np.nan)
            h.append(rec[key][1] if rec else np.nan)
        out[m] = (np.array(mu), np.array(h))
    return out


def fig_sweeps():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2))
    qs = [1.0, 0.7, 0.5, 0.3, 0.15]
    cs = [0.3, 0.5, 0.7, 0.9, 0.99]
    for ax, (tag, vals, sc, xl) in zip(axes, [("sparsity_q=", qs, "B", "Source reporting probability $q$ (scenario B)"),
                                              ("conflict_conf=", cs, "C", "Claimed confidence of the two contradicting sources (scenario C)")]):
        res = _sweep(tag, vals, sc, ["M1", "P1", "E1", "BG"])
        for m, (mu, h) in res.items():
            ax.errorbar(vals, mu, yerr=h, color=COL[m], marker="o", ms=4, capsize=2, lw=1.4, label=LAB[m])
        ax.set_xlabel(xl, fontsize=8)
        ax.set_ylabel("External return")
    axes[0].invert_xaxis()
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_s_sweeps_uncertainty.png", dpi=300)
    plt.close(fig)


def fig_lam_gamma():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2))
    lams = [0.0, 0.25, 0.5, 1.0, 2.0]
    for sc, ls in (("B", "-"), ("C", "--")):
        for m in ("E1", "P1"):
            res = _sweep("lam=", lams, sc, [m])[m]
            axes[0].errorbar(lams, res[0], yerr=res[1], color=COL[m], ls=ls, marker="o", ms=4, capsize=2, label=f"{LAB[m]}, scen. {sc}")
    axes[0].set_xlabel("Caution weight $\\lambda_4$")
    axes[0].set_ylabel("External return")
    axes[0].legend(fontsize=6.5, frameon=False)
    gams = [0.8, 0.9, 0.95, 0.99]
    for sc, ls in (("B", "-"), ("C", "--")):
        for m in ("E1", "M3"):
            res = _sweep("gamma=", gams, sc, [m])[m]
            axes[1].errorbar(gams, res[0], yerr=res[1], color=COL[m], ls=ls, marker="o", ms=4, capsize=2, label=f"{LAB[m]}, scen. {sc}")
    axes[1].set_xlabel("Training discount factor $\\gamma$")
    axes[1].legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_s_lambda_gamma.png", dpi=300)
    plt.close(fig)


def fig_budget_grid():
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.1))
    ns = [1000, 4000, 16000, 40000]
    for m in ("E1", "P1"):
        res = _sweep("budget=", ns, "B", [m])[m]
        axes[0].errorbar(ns, res[0], yerr=res[1], color=COL[m], marker="o", ms=4, capsize=2, label=LAB[m])
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Training episodes")
    axes[0].set_ylabel("External return (scenario B)")
    axes[0].legend(fontsize=7, frameon=False)
    gr = [0, 1, 2]
    for m in ("E1", "P1"):
        res = _sweep("grid=", gr, "B", [m])[m]
        axes[1].errorbar(gr, res[0], yerr=res[1], color=COL[m], marker="o", ms=4, capsize=2, label=LAB[m])
    axes[1].set_xticks(gr)
    axes[1].set_xlabel("Feature rounding (decimals)")
    # rules
    rules = ["dempster", "yager", "pcr5"]
    x = np.arange(3)
    for j, (m, c) in enumerate((("E1", 0.9), ("E1", 0.99), ("P1", 0.9), ("P1", 0.99))):
        mu = [S["sweeps"].get(f"rule={r}|conf={c}|C|{m}", {"ret": [np.nan, 0]})["ret"][0] for r in rules]
        hh = [S["sweeps"].get(f"rule={r}|conf={c}|C|{m}", {"ret": [np.nan, 0]})["ret"][1] for r in rules]
        axes[2].bar(x + (j - 1.5) * 0.2, mu, 0.2, yerr=hh, color=COL[m], alpha=0.55 if c == 0.99 else 1.0,
                    label=f"{m}, conf {c}", capsize=2, error_kw={"lw": 0.8})
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(["Dempster", "Yager", "PCR5"])
    axes[2].set_ylim(bottom=min(axes[2].get_ylim()[0], -20))
    axes[2].legend(fontsize=6.5, frameon=False)
    axes[2].set_xlabel("Fusion rule (scenario C)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_s_budget_grid_rule.png", dpi=300)
    plt.close(fig)


def fig_transfer():
    models = ["M1", "P1", "E1", "BG"]
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.6))
    sc = "ABCD"
    for ax, m in zip(axes, models):
        M = np.full((4, 4), np.nan)
        for i, a in enumerate(sc):
            for j, b in enumerate(sc):
                if a == b:
                    v = S["main"].get(f"{a}|{m}")
                    if v:
                        M[i, j] = v["ret"][0]
                else:
                    v = S["transfer"].get(f"{a}->{b}|{m}")
                    if v:
                        M[i, j] = v[0]
        im = ax.imshow(M, cmap="viridis")
        ax.set_xticks(range(4)); ax.set_xticklabels(list(sc))
        ax.set_yticks(range(4)); ax.set_yticklabels(list(sc))
        for i in range(4):
            for j in range(4):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i,j]:.1f}", ha="center", va="center", fontsize=6.5, color="w")
        ax.set_title(LAB[m], fontsize=8)
        ax.set_xlabel("Test scenario", fontsize=7)
        if m == "M1":
            ax.set_ylabel("Train scenario", fontsize=7)
        ax.grid(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_s_transfer.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    what = sys.argv[1:] or ["main", "cells", "replay", "factorial", "sweeps", "lam", "budget", "transfer"]
    fns = dict(main=fig_main, cells=fig_cells, replay=fig_replay, factorial=fig_factorial_diagram, sweeps=fig_sweeps,
               lam=fig_lam_gamma, budget=fig_budget_grid, transfer=fig_transfer)
    for w in what:
        try:
            fns[w]()
            print("ok", w)
        except Exception as e:
            print("FAIL", w, repr(e))
