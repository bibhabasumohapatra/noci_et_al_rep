#!/usr/bin/env python3
"""fig1_deep.png, fig1_looped.png, fig_init.png and RESULTS_table.md from results/."""
import json
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch

LS, ALPHAS, ARCHS = [6, 8, 12, 24], ["1", "sqrtL", "invL"], ["deep", "looped"]
SPEC_ALPHAS = ("1", "sqrtL")  # rows of the spec figures fig1_deep/fig1_looped
CMAPS = {6: "Purples", 8: "Reds", 12: "Greens", 24: "Blues"}
ROW_LABEL = {"1": r"Residual scaling: $\alpha_1=\alpha_2=1$",
             "sqrtL": r"Residual scaling: $\alpha_1=\alpha_2=\frac{1}{\sqrt{L}}$",
             "invL": r"Residual scaling: $\alpha_1=\alpha_2=\frac{1}{L}$"}
ALPHA_TXT = {"1": "1", "sqrtL": "1/√L", "invL": "1/L"}
RES = "results"


def load(arch, L, alpha):
    d = os.path.join(RES, f"{arch}_L{L}_a{alpha}")
    if not os.path.exists(os.path.join(d, "metrics.jsonl")):
        return None, None
    with open(os.path.join(d, "metrics.jsonl")) as f:
        recs = [json.loads(l) for l in f]
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    return recs, meta


def fig1(arch, alphas=SPEC_ALPHAS, out=None):
    fig, ax = plt.subplots(len(alphas), 5, figsize=(24, 3.75 * len(alphas)), sharex=True, squeeze=False,
                           layout="constrained")
    word = "Depth" if arch == "deep" else "Loops"
    for r, alpha in enumerate(alphas):
        stars, vocab = [], None
        for c, L in enumerate(LS):
            a = ax[r, c]
            a.set_ylim(0, 1.0)
            a.grid(alpha=0.3)
            if r == 0:
                a.set_title(f"{word}: {L}")
            recs, meta = load(arch, L, alpha)
            if recs is None:
                a.text(0.5, 0.5, "missing", ha="center", transform=a.transAxes)
                continue
            vocab = meta["tgt_vocab"]
            steps = [x["step"] for x in recs]
            cos = np.array([x["cos"] for x in recs])
            cmap = plt.get_cmap(CMAPS[L])
            for l in range(L):
                a.plot(steps, cos[:, l], color=cmap(0.2 + 0.8 * (l + 1) / L), lw=1)
            a.plot(0, cos[0, -1], marker="*", ms=14, color="gray", zorder=5)
            stars.append((a, cos[0, -1]))
            a.legend(handles=[plt.Line2D([], [], color=cmap(0.9), label=f"increasing {word.lower()}")],
                     loc="upper center", fontsize=8, frameon=False)
            ax[r, 4].plot(steps, [x["train_nll"] for x in recs], color=cmap(0.7), lw=1,
                          label=f"{word}: {L}")
        for (a1, y1), (a2, y2) in zip(stars, stars[1:]):
            fig.add_artist(ConnectionPatch((0, y1), (0, y2), "data", "data", axesA=a1, axesB=a2,
                                           ls="--", color="gray", lw=1))
        la = ax[r, 4]
        if vocab:
            la.axhline(math.log(vocab), ls="--", color="gray", lw=1)
            la.text(0.95, math.log(vocab) + 0.2, "random prediction", ha="right",
                    transform=la.get_yaxis_transform(), fontsize=8)
        la.set_ylim(2, 12)
        la.grid(alpha=0.3)
        la.legend(fontsize=8, loc="lower left")
        if r == 0:
            la.set_title("Training loss")
        ax[r, 0].set_ylabel(ROW_LABEL[alpha])
    fig.supxlabel("Training steps")
    fig.supylabel("Tokens average cosine angle")
    fig.suptitle(f"{arch.upper()} POST-LN Transformer, IWSLT'14 De-En, Adam")
    fig.savefig(out or f"fig1_{arch}.png", dpi=150)
    plt.close(fig)


def fig_init():
    path = os.path.join(RES, "init", "init_cosines.jsonl")
    if not os.path.exists(path):
        print("no init results")
        return
    g = defaultdict(list)
    with open(path) as f:
        for l in f:
            x = json.loads(l)
            g[(x["arch"], x["alpha"], x["L"])].append(x["cos"][-1])
    fig, a = plt.subplots(figsize=(6, 4.5))
    styles = {"deep": "-", "looped": "--"}
    colors = {"1": "C3", "sqrtL": "C0", "invL": "C2"}
    for arch in ARCHS:
        for alpha in ALPHAS:
            v = [g[(arch, alpha, L)] for L in LS]
            if not all(v):
                continue
            a.errorbar(LS, [np.mean(x) for x in v], yerr=[np.std(x) for x in v], ls=styles[arch],
                       color=colors[alpha], marker="o", capsize=3,
                       label=f"{arch}, α={ALPHA_TXT[alpha]}")
    a.set_xlabel("L (depth / loops)")
    a.set_ylabel("step-0 cosine, last encoder layer")
    a.set_xticks(LS)
    a.set_ylim(0, 1)
    a.grid(alpha=0.3)
    a.legend()
    fig.tight_layout()
    fig.savefig("fig_init.png", dpi=150)
    plt.close(fig)


def table():
    rows = ["| arch | L | α | step-0 last-layer cos | final train loss (nats) | final step |",
            "|---|---|---|---|---|---|"]
    for arch in ARCHS:
        for alpha in ALPHAS:
            for L in LS:
                recs, _ = load(arch, L, alpha)
                if recs is None:
                    rows.append(f"| {arch} | {L} | {alpha} | – | – | – |")
                    continue
                rows.append(f"| {arch} | {L} | {alpha} | {recs[0]['cos'][-1]:.3f} | "
                            f"{recs[-1].get('train_nll', float('nan')):.3f} | {recs[-1]['step']} |")
    with open("RESULTS_table.md", "w") as f:
        f.write("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    for arch in ARCHS:
        fig1(arch)
    fig1("looped", ("sqrtL", "invL"), "fig1_looped_invL.png")  # Task 2: 1/sqrt(L) vs 1/L loops
    fig_init()
    table()
