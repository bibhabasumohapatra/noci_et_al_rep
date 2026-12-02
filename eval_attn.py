#!/usr/bin/env python3
"""DIAGNOSTIC (not in spec): which sublayer builds the shared component during training?
Instrumented deep L6 alpha=1/sqrtL checkpoints (results_instr/), fixed probe, eval mode.
Per encoder layer:
  cos_attn / cos_ffn / cos_mid / cos_out - mean pairwise token cosine of the attention-sublayer
      output, the FFN output, the post-attention LN output, and the layer output
  ent  - attention entropy / log(#keys)   (1 = uniform, 0 = one key)
  eos  - attention mass on the source EOS (uniform would be 1/#keys)
  top  - mass on the single most-attended key per sentence (same key for all queries -> collapse)
  unif - mean 1/#keys, the uniform-attention reference for eos/top
-> results_instr/deep_L6_asqrtL/attn_diag.jsonl"""
import argparse
import json
import math

import torch
import torch.nn.functional as F

from train import Dictionary, Seq2Seq, _offdiag_cos, collate, load_split

RUN = "results_instr/deep_L6_asqrtL"
STEPS = (0, 4000, 6000, 10000)


def attn_weights(mha, x, pad):
    B, T, D = x.shape
    hd = D // mha.h
    q = mha.q(x).view(B, T, mha.h, hd).transpose(1, 2)
    k = mha.k(x).view(B, T, mha.h, hd).transpose(1, 2)
    s = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
    s = s.masked_fill(pad[:, None, None, :], float("-inf"))
    return s.softmax(-1)  # B, h, Tq, Tk


@torch.no_grad()
def main():
    with open(f"{RUN}/meta.json") as f:
        a = argparse.Namespace(**{"ffn_init": "xavier", **json.load(f)["args"]})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sd = Dictionary(f"{a.data_dir}/train.de")
    td = Dictionary(f"{a.data_dir}/train.en")
    vsrc, _ = load_split(a.data_dir, "valid", sd, td)
    probe, _, _ = collate(list(range(a.probe_size)), vsrc, vsrc, device)

    out = open(f"{RUN}/attn_diag.jsonl", "w")
    print("step layer | cos_attn cos_ffn cos_mid cos_out | ent eos top unif", flush=True)
    for step in STEPS:
        torch.manual_seed(a.seed)
        model = Seq2Seq(a, len(sd), len(td)).to(device)
        if step:
            model.load_state_dict(torch.load(f"{RUN}/ckpt_{step}.pt", map_location=device))
        model.eval()
        x, pad = model.embed(probe, model.src_emb)
        keep = (~pad).double()
        n = keep.sum(1)
        B = probe.shape[0]
        eos_idx = (n - 1).long()
        for i in range(model.L):
            lay = model.layer(model.enc, i)
            a_out = lay.attn(x, x, pad, False)
            w = attn_weights(lay.attn, x, pad).double()
            h = lay.ln1(x + model.alpha * a_out)
            f_out = lay.fc2(F.relu(lay.fc1(h)))
            x = lay.ln2(h + model.alpha * f_out)

            H = w.shape[1]
            qm = keep[:, None, :]  # B,1,Tq
            ent = -(w * w.clamp_min(1e-30).log()).sum(-1) / torch.log(n)[:, None, None]
            ent = ((ent * qm).sum((1, 2)) / (n * H)).mean().item()
            w_eos = w[torch.arange(B, device=device), :, :, eos_idx]  # B,h,Tq
            eos = ((w_eos * qm).sum((1, 2)) / (n * H)).mean().item()
            col = (w * qm[..., None]).sum((1, 2)) / (n * H)[:, None]  # B,Tk: mean mass received
            top = col.max(-1).values.mean().item()
            unif = (1.0 / n).mean().item()
            rec = {"step": step, "layer": i + 1,
                   "cos_attn": _offdiag_cos(a_out.double(), keep),
                   "cos_ffn": _offdiag_cos(f_out.double(), keep),
                   "cos_mid": _offdiag_cos(h.double(), keep),
                   "cos_out": _offdiag_cos(x.double(), keep),
                   "attn_entropy_norm": ent, "eos_share": eos, "top_key_share": top, "uniform": unif}
            out.write(json.dumps(rec) + "\n")
            print(f"{step} {i + 1} | {rec['cos_attn']:.3f} {rec['cos_ffn']:.3f} {rec['cos_mid']:.3f} "
                  f"{rec['cos_out']:.3f} | {ent:.3f} {eos:.3f} {top:.3f} {unif:.3f}", flush=True)
    out.close()


if __name__ == "__main__":
    main()
