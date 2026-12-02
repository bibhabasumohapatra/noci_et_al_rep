#!/usr/bin/env python3
"""EXTENSION (not in the paper): token-Gram conditioning at initialisation vs speed of learning.

Step 1  For every config (softmax: deep+looped; taylor2 linear attention: deep) x alpha x L, seeds
        0-4, rebuild the model at init exactly as train.py does (torch.manual_seed(seed) then
        Seq2Seq) and log spectrum_stats of the last encoder layer on the fixed 64-sentence probe.
        Correlate (seed 0) with the existing training curves in results/.
Step 2  Frozen features -> linear readout by full-batch GD (theory check).
        X = unit-normalised last-layer encoder tokens of 256 validation sentences (N x d),
        Y = fixed random 64-dim code of the source token at that position (needs token-specific
        information). f(W) = ||XW - Y||^2 / 2N, H = X^T X / N, eta = 1/lambda_max, W0 = 0.
        Measured excess loss f_k - f* vs the exact prediction
        1/2 sum_i lambda_i (1 - eta lambda_i)^{2k} ||(U^T W*)_i||^2, floor f*/f_0, steps to 1%.
Writes results_cond/{init_spectra,readout,train_speed}.jsonl and fig_cond.png."""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import (ALPHAS, LS, REL_TOL, Dictionary, Seq2Seq, collate, load_split,  # noqa: E402
                   spectrum_stats)

OUT = "results_cond"
K_STEPS = 3000
CODE_DIM = 64


def base_args():
    p = argparse.ArgumentParser()
    for k, v in dict(d=512, ffn=2048, heads=4, dropout=0.3, attn_dropout=0.1, relu_dropout=0.1,
                     data_dir="data/iwslt14.tokenized.de-en").items():
        p.add_argument(f"--{k}", type=type(v), default=v)
    return p.parse_args([])


def configs():
    for attn, archs in (("softmax", ("deep", "looped")), ("taylor2", ("deep",))):
        for arch in archs:
            for alpha in ALPHAS:
                for L in LS:
                    yield attn, arch, alpha, L


@torch.no_grad()
def last_layer(model, src):
    model.eval()
    _, pad, outs = model.encode(src, keep_layers=True)
    return outs[-1], ~pad


@torch.no_grad()
def readout(X, Y):
    """Full-batch GD on least squares; returns measured + predicted excess-loss curves."""
    N = X.shape[0]
    H = X.T @ X / N
    ev, U = torch.linalg.eigh(H)
    ev = ev.clamp_min(0)
    nz = ev > REL_TOL * ev[-1]
    Wstar = U[:, nz] @ ((U[:, nz].T @ (X.T @ Y / N)) / ev[nz][:, None])
    f = lambda W: 0.5 * ((X @ W - Y) ** 2).sum().item() / N  # noqa: E731
    fstar, f0 = f(Wstar), f(torch.zeros_like(Wstar))
    eta = 1.0 / ev[-1]
    proj2 = ((U.T @ Wstar) ** 2).sum(1)  # ||(U^T W*)_i||^2
    ks = sorted(set(np.unique(np.logspace(0, np.log10(K_STEPS), 60).astype(int)).tolist() + [0]))
    W, meas, pred, k = torch.zeros_like(Wstar), [], [], 0
    g_const = X.T @ Y / N
    for target in ks:
        while k < target:
            W -= eta * (H @ W - g_const)
            k += 1
        meas.append(f(W) - fstar)
        pred.append((0.5 * (ev * (1 - eta * ev) ** (2 * k) * proj2).sum()).item())
    gap = f0 - fstar
    rel = np.array(meas) / gap if gap > 0 else np.zeros(len(meas))
    hit = [kk for kk, r in zip(ks, rel) if r < 0.01]
    return {"N": N, "f0": f0, "fstar": fstar, "floor_frac": fstar / f0, "gap_frac": gap / f0,
            "kappa_eff": (ev[-1] / ev[nz].min()).item(), "rank": int(nz.sum()),
            "lmin_rel": (ev[0] / ev[-1]).item(), "steps_to_1pct": hit[0] if hit else None,
            "ks": ks, "excess_meas": meas, "excess_pred": pred}


def train_speed(run_dir):
    p = f"{run_dir}/metrics.jsonl"
    if not os.path.exists(p):
        return None
    recs = [json.loads(l) for l in open(p)]
    nll = {r["step"]: r["train_nll"] for r in recs if r["step"] > 0 and "train_nll" in r}
    hit5 = [s for s in sorted(nll) if nll[s] < 5.0]
    return {"steps_to_5nats": hit5[0] if hit5 else None, "nll_1000": nll.get(1000),
            "nll_2000": nll.get(2000), "nll_10000": nll.get(10000)}


def main():
    os.makedirs(OUT, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    a0 = base_args()
    sd = Dictionary(f"{a0.data_dir}/train.de")
    td = Dictionary(f"{a0.data_dir}/train.en")
    vsrc, _ = load_split(a0.data_dir, "valid", sd, td)
    probe, _, _ = collate(list(range(64)), vsrc, vsrc, device)
    big, _, _ = collate(list(range(256)), vsrc, vsrc, device)
    gen = torch.Generator().manual_seed(1234)
    code = (torch.randn(len(sd), CODE_DIM, generator=gen, dtype=torch.float64) / CODE_DIM ** 0.5).to(device)

    fs = open(f"{OUT}/init_spectra.jsonl", "w")
    fr = open(f"{OUT}/readout.jsonl", "w")
    ft = open(f"{OUT}/train_speed.jsonl", "w")
    for attn, arch, alpha, L in configs():
        b = argparse.Namespace(**{**vars(a0), "arch": arch, "alpha": alpha, "L": L, "attn": attn,
                                  "ffn_init": "xavier"})
        tag = {"attn": attn, "arch": arch, "alpha": alpha, "L": L}
        for seed in range(5):
            torch.manual_seed(seed)
            model = Seq2Seq(b, len(sd), len(td)).to(device)
            x, keep = last_layer(model, probe)
            st = spectrum_stats(x, keep)
            fs.write(json.dumps({**tag, "seed": seed, **st}) + "\n")
            if seed == 0:
                xb, kb = last_layer(model, big)
                X = F.normalize(xb[kb].double(), dim=-1)
                Y = code[big[kb]]
                r = readout(X, Y)
                fr.write(json.dumps({**tag, "rho": st["sent_rho_mean"], **r}) + "\n")
                root = "results" if attn == "softmax" else "results_lin"
                suffix = "" if attn == "softmax" else f"_{attn}"
                sp = train_speed(f"{root}/{arch}_L{L}_a{alpha}{suffix}")
                if sp:
                    ft.write(json.dumps({**tag, **st, **sp}) + "\n")
                print(attn, arch, alpha, L, f"rho {st['sent_rho_mean']:.3f}",
                      f"kappa_sent_med {st['sent_kappa_eff_median']:.3g}",
                      f"pool_kappa {st['pool_kappa_eff']:.3g} pool_erank {st['pool_erank']:.1f}",
                      f"| readout floor {r['floor_frac']:.3f} kappa {r['kappa_eff']:.3g}",
                      f"steps1% {r['steps_to_1pct']}", f"| train {sp}", flush=True)
            del model
            torch.cuda.empty_cache()
    for f in (fs, fr, ft):
        f.close()
    plot()


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm

    S = [json.loads(l) for l in open(f"{OUT}/init_spectra.jsonl")]
    R = [json.loads(l) for l in open(f"{OUT}/readout.jsonl")]
    T = [json.loads(l) for l in open(f"{OUT}/train_speed.jsonl")]
    mk = {("softmax", "deep"): "o", ("softmax", "looped"): "s", ("taylor2", "deep"): "^"}
    col = {"1": "C3", "sqrtL": "C0", "invL": "C2"}
    fig, ax = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)

    a = ax[0, 0]
    for s in S:
        a.scatter(s["sent_rho_mean"], s["sent_kappa_eff_median"], marker=mk[(s["attn"], s["arch"])],
                  color=col[s["alpha"]], s=18, alpha=0.6)
    r = np.linspace(0.0, 0.999, 300)
    for n in (10, 25, 40):
        a.plot(r, (1 + (n - 1) * r) / (1 - r), "k", lw=0.8, alpha=0.5)
        a.text(0.995, (1 + (n - 1) * 0.995) / 0.005, f"n={n}", fontsize=7, ha="right")
    a.set_yscale("log")
    a.set_xlabel(r"mean token cosine $\rho$ (last encoder layer, init)")
    a.set_ylabel(r"within-sentence $\kappa_{eff}$ (median)")
    a.set_title("(a) conditioning vs cosine; lines: equal-cosine theory")

    a = ax[0, 1]
    for r_ in sorted((x for x in R if x["attn"] == "softmax"), key=lambda x: x["rho"]):
        c = cm.plasma(min(r_["rho"], 1.0) * 0.9)
        ks = np.maximum(r_["ks"], 1)
        rel = np.array(r_["excess_meas"]) / max(r_["f0"] - r_["fstar"], 1e-30)
        relp = np.array(r_["excess_pred"]) / max(r_["f0"] - r_["fstar"], 1e-30)
        a.plot(ks, np.maximum(rel, 1e-8), color=c, lw=1)
        a.plot(ks, np.maximum(relp, 1e-8), ":", color="k", lw=0.6)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_ylim(1e-6, 1.5)
    a.set_xlabel("GD step k")
    a.set_ylabel(r"$(f_k - f^*)/(f_0 - f^*)$")
    a.set_title(r"(b) frozen-feature readout; colour = $\rho$ (dark low), dotted = theory")

    a = ax[0, 2]
    for r_ in R:
        a.scatter(r_["rho"], r_["floor_frac"], marker=mk[(r_["attn"], r_["arch"])], color=col[r_["alpha"]])
    a.set_xlabel(r"$\rho$")
    a.set_ylabel(r"floor $f^*/f_0$ (unreachable fraction)")
    a.set_title("(c) readout loss floor (rank deficiency)")

    a = ax[1, 0]
    for r_ in R:
        k = r_["steps_to_1pct"]
        a.scatter(r_["rho"], k if k else K_STEPS * 1.5, marker=mk[(r_["attn"], r_["arch"])],
                  edgecolors=col[r_["alpha"]], facecolors="none" if k is None else col[r_["alpha"]])
    a.axhline(K_STEPS, color="0.6", lw=0.8, ls="--")
    a.set_yscale("log")
    a.set_xlabel(r"$\rho$")
    a.set_ylabel("GD steps until 1% of reducible gap (hollow: not reached)")
    a.set_title("(d) readout convergence speed")

    for j, (key, lab) in enumerate((("steps_to_5nats", "training steps to NLL < 5 nats (hollow: never)"),
                                   ("nll_2000", "training NLL at step 2000 (nats)"))):
        a = ax[1, 1 + j]
        for t in T:
            v = t[key]
            a.scatter(t["sent_rho_mean"], v if v is not None else 10000 * 1.2,
                      marker=mk[(t["attn"], t["arch"])], edgecolors=col[t["alpha"]],
                      facecolors="none" if v is None else col[t["alpha"]])
            a.annotate(str(t["L"]), (t["sent_rho_mean"], v if v is not None else 12000), fontsize=7)
        a.set_xlabel(r"$\rho$ at init (seed 0)")
        a.set_ylabel(lab)
        a.set_title(f"({'ef'[j]}) Adam training vs init cosine; numbers = L")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker=m, ls="", color="k", label=f"{p} {q}") for (p, q), m in mk.items()]
    h += [Line2D([], [], marker="o", ls="", color=c, label=f"alpha={k}") for k, c in col.items()]
    ax[0, 2].legend(handles=h, fontsize=8)
    fig.savefig("fig_cond.png", dpi=110)
    print("wrote fig_cond.png", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "plot":
        plot()
    else:
        main()
