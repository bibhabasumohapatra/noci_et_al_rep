"""Fidelity check figure: deep L=12, Xavier FFN init (results/) vs fairseq nn.Linear FFN init
(results_ffninit/). Rows: alpha=1, alpha=1/sqrt(L). Writes fig_ffninit.png."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

RUNS = {"xavier": "results", "fairseq": "results_ffninit"}
ROWS = [("1", r"$\alpha=1$"), ("sqrtL", r"$\alpha=1/\sqrt{L}$")]
L = 12


def load(root, alpha):
    with open(f"{root}/deep_L{L}_a{alpha}/metrics.jsonl") as f:
        return [json.loads(l) for l in f]


fig, ax = plt.subplots(2, 4, figsize=(19, 8), constrained_layout=True)
cmap = cm.viridis
for r, (alpha, lab) in enumerate(ROWS):
    recs = {k: load(v, alpha) for k, v in RUNS.items()}
    for c, k in enumerate(RUNS):
        rs = recs[k]
        steps = [x["step"] for x in rs]
        for i in range(L):
            ax[r, c].plot(steps, [x["cos"][i] for x in rs], color=cmap(i / (L - 1)), lw=1,
                          label=f"layer {i + 1}" if i in (0, L // 2 - 1, L - 1) else None)
        ax[r, c].set_title(f"{lab}: {k} FFN init, cosine per encoder layer")
        ax[r, c].set_ylim(0, 1.02)
        ax[r, c].set_xlabel("step")
        ax[r, c].set_ylabel("mean token cosine")
        ax[r, c].legend(fontsize=8, loc="upper right")
    for k, ls in (("xavier", "-"), ("fairseq", "--")):
        rs = [x for x in recs[k] if "train_nll" in x and x["step"] > 0]
        ax[r, 2].plot([x["step"] for x in rs], [x["train_nll"] for x in rs], ls, color="k", lw=1, label=k)
    ax[r, 2].set_title(f"{lab}: training NLL (nats)")
    ax[r, 2].set_xlabel("step")
    ax[r, 2].legend()
    # Layer profile at 10k: where along depth the alignment sits.
    for k, ls in (("xavier", "-o"), ("fairseq", "--s")):
        last = recs[k][-1]
        ax[r, 3].plot(range(1, L + 1), last["cos"], ls, color="k", ms=4, lw=1,
                      label=f"{k}, step {last['step']}")
        ax[r, 3].plot(range(1, L + 1), recs[k][0]["cos"], ls, color="0.6", ms=3, lw=1,
                      label=f"{k}, step 0")
    ax[r, 3].set_title(f"{lab}: cosine vs layer")
    ax[r, 3].set_xlabel("encoder layer")
    ax[r, 3].set_ylim(0, 1.02)
    ax[r, 3].legend(fontsize=8)
fig.suptitle(f"Deep post-LN, L={L}: Xavier vs fairseq-default FFN initialization (seed 0)")
fig.savefig("fig_ffninit.png", dpi=110)
print("wrote fig_ffninit.png")
