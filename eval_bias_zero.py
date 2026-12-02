#!/usr/bin/env python3
"""DIAGNOSTIC (not in spec): does the output-LayerNorm bias explain the late cosine rise?
Loads the instrumented deep L6 alpha=1/sqrtL checkpoints (results_instr/) and measures the
per-layer cosine on the fixed probe, eval mode, for three variants:
  trained          - weights as saved
  last_ln2_bias0   - last encoder layer's output-LN bias set to 0
  all_enc_ln_bias0 - every encoder LayerNorm bias set to 0
Step 0 is the re-initialised model (all biases are 0 there anyway). -> results_instr/bias_zero.jsonl"""
import argparse
import json

import torch

from train import Dictionary, Seq2Seq, collate, layer_cosines, load_split

RUN = "results_instr/deep_L6_asqrtL"
STEPS = (0, 4000, 6000, 10000)


def main():
    with open(f"{RUN}/meta.json") as f:
        a = argparse.Namespace(**{"ffn_init": "xavier", **json.load(f)["args"]})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sd = Dictionary(f"{a.data_dir}/train.de")
    td = Dictionary(f"{a.data_dir}/train.en")
    vsrc, _ = load_split(a.data_dir, "valid", sd, td)
    probe, _, _ = collate(list(range(a.probe_size)), vsrc, vsrc, device)

    def build(step):
        torch.manual_seed(a.seed)
        m = Seq2Seq(a, len(sd), len(td)).to(device)
        if step:
            m.load_state_dict(torch.load(f"{RUN}/ckpt_{step}.pt", map_location=device))
        return m.eval()

    def last_ln2_bias0(m):
        m.enc[-1].ln2.bias.zero_()

    def all_enc_ln_bias0(m):
        for layer in m.enc:
            layer.ln1.bias.zero_()
            layer.ln2.bias.zero_()

    variants = [("trained", None), ("last_ln2_bias0", last_ln2_bias0),
                ("all_enc_ln_bias0", all_enc_ln_bias0)]
    print("step | last-layer cos: " + " ".join(v for v, _ in variants), flush=True)
    with open(f"{RUN}/bias_zero.jsonl", "w") as f:
        for step in STEPS:
            row = []
            for name, fn in variants:
                m = build(step)
                if fn is not None:
                    with torch.no_grad():
                        fn(m)
                cos = layer_cosines(m, probe)
                f.write(json.dumps({"step": step, "variant": name, "cos": cos}) + "\n")
                row.append(cos[-1])
            print(step, "|", " ".join(f"{x:.3f}" for x in row), flush=True)


if __name__ == "__main__":
    main()
