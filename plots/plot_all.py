#!/usr/bin/env python3
"""Final figures for the extension experiments + one machine-readable summary.
fig_lin.png   Taylor-2 linear attention, deep: per-layer cosine (Fig.1 style) + loss vs softmax
fig_sgd.png   plain SGD (lr 0.1) vs Adam: loss, last-layer cosine, within-sentence kappa_eff
fig_kappa_loss.png  loss at 2k/10k vs init kappa_eff, Adam and SGD in separate panels
results_all.json    every final number used in the report"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

LS = [6, 8, 12, 24]


def load(path):
    p = f"{path}/metrics.jsonl"
    if not os.path.exists(p):
        return None
    return [r for r in (json.loads(l) for l in open(p)) if "cos" in r]


def at(recs, step, key="train_nll"):
    for r in recs:
        if r["step"] == step:
            return r.get(key)
    return None


summary = {"softmax": {}, "taylor2": {}, "sgd": {}, "init_kappa": {}}
for r in (json.loads(l) for l in open("results_cond/init_spectra.jsonl")):
    if r["seed"] == 0:
        summary["init_kappa"][f"{r['attn']}_{r['arch']}_L{r['L']}_a{r['alpha']}"] = {
            "rho": r["sent_rho_mean"], "kappa_sent_median": r["sent_kappa_eff_median"],
            "pool_kappa": r["pool_kappa_eff"], "pool_erank": r["pool_erank"]}

# ------------------------------------------------------------------ fig_lin
fig, ax = plt.subplots(2, 5, figsize=(24, 8.5), constrained_layout=True)
for row, (alpha, lab) in enumerate((("1", r"$\alpha=1$"), ("sqrtL", r"$\alpha=1/\sqrt{L}$"))):
    for c, L in enumerate(LS):
        recs = load(f"results_lin/deep_L{L}_a{alpha}_taylor2")
        if recs is None:
            continue
        steps = [r["step"] for r in recs]
        for i in range(L):
            ax[row, c].plot(steps, [r["cos"][i] for r in recs], color=cm.viridis(i / (L - 1)), lw=1)
        sm = load(f"results/deep_L{L}_a{alpha}")
        if sm:
            ax[row, c].plot([r["step"] for r in sm], [r["cos"][-1] for r in sm], "k--", lw=1,
                            label="softmax, last layer")
            ax[row, c].legend(fontsize=8, loc="upper right")
        ax[row, c].set_ylim(-0.05, 1.02)
        ax[row, c].set_title(f"Taylor-2, {lab}, L={L} (colour = layer)")
        ax[row, c].set_xlabel("step")
        ax[row, c].set_ylabel("mean token cosine")
        for name, rr in (("taylor2", recs), ("softmax", sm)):
            if rr:
                summary[name][f"deep_L{L}_a{alpha}"] = {
                    "cos0": rr[0]["cos"][-1], "cos10k": rr[-1]["cos"][-1],
                    "nll2k": at(rr, 2000), "nll10k": at(rr, 10000)}
        a = ax[row, 4]
        col = cm.plasma(c / 4)
        a.plot([r["step"] for r in recs if r["step"] > 0], [r["train_nll"] for r in recs if r["step"] > 0],
               color=col, lw=1, label=f"Taylor-2 L={L}")
        if sm:
            a.plot([r["step"] for r in sm if r["step"] > 0], [r["train_nll"] for r in sm if r["step"] > 0],
                   "--", color=col, lw=1, label=f"softmax L={L}")
    ax[row, 4].set_title(f"{lab}: training NLL (nats)")
    ax[row, 4].set_xlabel("step")
    ax[row, 4].legend(fontsize=7, ncol=2)
fig.suptitle("Deep post-LN, 2nd-order Taylor linear attention vs softmax (Adam, seed 0)")
fig.savefig("fig_lin.png", dpi=100)
plt.close(fig)

# also record softmax looped + deep invL init for completeness
for arch in ("deep", "looped"):
    for alpha in ("1", "sqrtL", "invL"):
        for L in LS:
            rr = load(f"results/{arch}_L{L}_a{alpha}")
            if rr and f"{arch}_L{L}_a{alpha}" not in summary["softmax"]:
                summary["softmax"][f"{arch}_L{L}_a{alpha}"] = {
                    "cos0": rr[0]["cos"][-1], "cos10k": rr[-1]["cos"][-1],
                    "nll2k": at(rr, 2000), "nll10k": at(rr, 10000)}

# ------------------------------------------------------------------ fig_sgd
SGD = [(12, "invL"), (12, "sqrtL"), (6, "1"), (8, "1"), (12, "1")]
fig, ax = plt.subplots(1, 3, figsize=(20, 5.5), constrained_layout=True)
for k, (L, alpha) in enumerate(SGD):
    recs = load(f"results_sgd/deep_L{L}_a{alpha}_sgd_lr0.1")
    if recs is None:
        continue
    col = f"C{k}"
    rho0 = recs[0]["spec"]["sent_rho_mean"]
    name = f"L={L} a={alpha} (rho0={rho0:.2f})"
    st = [r["step"] for r in recs if r["step"] > 0]
    ax[0].plot(st, [r["train_nll"] for r in recs if r["step"] > 0], color=col, lw=1.2, label="SGD " + name)
    ad = load(f"results/deep_L{L}_a{alpha}")
    if ad:
        ax[0].plot([r["step"] for r in ad if r["step"] > 0], [r["train_nll"] for r in ad if r["step"] > 0],
                   ":", color=col, lw=1, label="Adam " + name)
    ax[1].plot([r["step"] for r in recs], [r["cos"][-1] for r in recs], color=col, lw=1.2, label=name)
    sp = [(r["step"], r["spec"]["sent_kappa_eff_median"]) for r in recs if "spec" in r and "sent_kappa_eff_median" in r["spec"]]
    ax[2].plot([s for s, _ in sp], [v for _, v in sp], color=col, lw=1.2, label=name)
    summary["sgd"][f"deep_L{L}_a{alpha}"] = {
        "rho0": rho0, "kappa0": recs[0]["spec"]["sent_kappa_eff_median"],
        "kappa10k": sp[-1][1] if sp else None, "cos10k": recs[-1]["cos"][-1],
        "nll2k": at(recs, 2000), "nll10k": at(recs, 10000)}
ax[0].set_title("training NLL (solid SGD lr 0.1, dotted Adam)")
ax[0].set_ylim(1.5, 9)
ax[1].set_title("last-layer token cosine (SGD)")
ax[2].set_title(r"within-sentence $\kappa_{eff}$ (median), last encoder layer (SGD)")
ax[2].set_yscale("log")
for a in ax:
    a.set_xlabel("step")
    a.legend(fontsize=7)
fig.suptitle("Deep post-LN softmax, plain SGD (momentum 0, lr 0.1, warmup 500)")
fig.savefig("fig_sgd.png", dpi=100)
plt.close(fig)

# ------------------------------------------------------------------ fig_kappa_loss
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
for j, (title, pts) in enumerate((
        ("Adam (softmax, deep + looped)",
         [(summary["init_kappa"].get(f"softmax_{k}"), v) for k, v in summary["softmax"].items()]),
        ("plain SGD (deep, lr 0.1)",
         [(summary["init_kappa"].get(f"softmax_{k}"), v) for k, v in summary["sgd"].items()]))):
    for key, mk in (("nll2k", "o"), ("nll10k", "s")):
        xs = [ik["kappa_sent_median"] for ik, v in pts if ik and v.get(key) is not None]
        ys = [v[key] for ik, v in pts if ik and v.get(key) is not None]
        ax[j].scatter(xs, ys, marker=mk, label={"nll2k": "NLL at 2k", "nll10k": "NLL at 10k"}[key])
    ax[j].set_xscale("log")
    ax[j].set_xlabel(r"within-sentence $\kappa_{eff}$ at init (median, seed 0)")
    ax[j].set_ylabel("training NLL (nats)")
    ax[j].set_title(title)
    ax[j].legend()
fig.savefig("fig_kappa_loss.png", dpi=100)
plt.close(fig)

json.dump(summary, open("results_all.json", "w"), indent=1)
for sec in ("taylor2", "sgd"):
    print(f"== {sec}")
    for k, v in summary[sec].items():
        print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})
print("wrote fig_lin.png fig_sgd.png fig_kappa_loss.png results_all.json", flush=True)
