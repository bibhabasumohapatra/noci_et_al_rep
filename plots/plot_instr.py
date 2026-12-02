#!/usr/bin/env python3
"""DIAGNOSTIC plots for the instrumented deep L6 alpha=1/sqrtL run (results_instr/) vs the
original run (results/). Writes fig_instr.png. Not part of the spec figures."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORIG = "results/deep_L6_asqrtL/metrics.jsonl"
INST = "results_instr/deep_L6_asqrtL/metrics.jsonl"


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


orig, inst = load(ORIG), load(INST)
st = [r for r in inst if "stats" in r]
s = [r["step"] for r in st]

C_ORIG, C_NODROP, C_DROP = "#888888", "#1f4e79", "#c05a00"

fig, ax = plt.subplots(2, 3, figsize=(14, 8))

a = ax[0, 0]
a.plot([r["step"] for r in orig], [r["cos"][-1] for r in orig], color=C_ORIG, ls="--", label="original run (eval, probe)")
a.plot(s, [r["stats"]["raw_nodrop"] for r in st], color=C_NODROP, label="instrumented, dropout off")
a.plot(s, [r["stats"]["raw_drop"] for r in st], color=C_DROP, label="instrumented, dropout on")
a.set_title("Last-layer cosine (raw)")
a.set_ylabel("mean pairwise cosine")
a.legend(fontsize=8)

a = ax[0, 1]
a.plot(s, [r["stats"]["centred_nodrop"] for r in st], color=C_NODROP, label="dropout off")
a.plot(s, [r["stats"]["centred_drop"] for r in st], color=C_DROP, label="dropout on")
a.axhline(0, color="black", lw=0.6)
a.set_title("Last-layer cosine after removing each sentence's mean")
a.set_ylabel("mean pairwise cosine (centred)")
a.legend(fontsize=8)

a = ax[0, 2]
a.plot(s, [r["stats"]["meanvec_ratio_nodrop"] for r in st], color=C_NODROP, label="dropout off")
a.plot(s, [r["stats"]["meanvec_ratio_drop"] for r in st], color=C_DROP, label="dropout on")
a.set_title("Shared-offset share ||mean|| / mean token norm")
a.set_ylabel("ratio")
a.legend(fontsize=8)

a = ax[1, 0]
a.plot(s, [r["stats"]["ln2_gain_norm"] for r in st], color=C_NODROP)
a.set_title("Last encoder LayerNorm gain, ||gamma||")
a.set_ylabel("norm")
a.set_xlabel("update")

a = ax[1, 1]
a.plot(s, [r["stats"]["ln2_bias_norm"] for r in st], color=C_NODROP)
a.set_title("Last encoder LayerNorm bias, ||beta||")
a.set_ylabel("norm")
a.set_xlabel("update")

a = ax[1, 2]
a.plot([r["step"] for r in orig], [r["train_nll"] for r in orig], color=C_ORIG, ls="--", label="original run")
a.plot([r["step"] for r in inst], [r["train_nll"] for r in inst], color=C_NODROP, label="instrumented run")
a.set_title("Training loss (nats)")
a.set_ylabel("NLL per token")
a.set_xlabel("update")
a.legend(fontsize=8)

for x in ax.flat:
    x.grid(alpha=0.25, lw=0.5)
    x.set_xlim(0, 10000)
for x in ax[0]:
    x.set_xlabel("update")

fig.suptitle("Deep L=6, alpha=1/sqrt(L): where the late cosine rise comes from (diagnostic)", fontsize=12)
fig.tight_layout()
out = "fig_instr.png"
fig.savefig(out, dpi=130)
print("wrote", os.path.abspath(out), flush=True)
