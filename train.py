#!/usr/bin/env python3
"""Fig. 1 of Noci et al. 2022 (arXiv 2206.03126): POST-LN encoder-decoder Transformer on
IWSLT'14 De->En, DEEP (L independent layers) vs LOOPED (one layer applied L times).
Spec: replicate.MD. Plain PyTorch, fairseq conventions where the spec is silent."""
import argparse
import json
import math
import os
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BOS, PAD, EOS, UNK = 0, 1, 2, 3  # fairseq dictionary convention
LS, ALPHAS, ARCHS = [6, 8, 12, 24], ["1", "sqrtL", "invL"], ["deep", "looped"]  # invL: Task 2 (alpha=1/L)


# ----------------------------------------------------------------------------- data
class Dictionary:
    def __init__(self, train_path):
        cnt = Counter()
        with open(train_path) as f:
            for line in f:
                cnt.update(line.split())
        self.symbols = ["<s>", "<pad>", "</s>", "<unk>"]
        self.symbols += [w for w, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))]
        i = 0
        while len(self.symbols) % 8:
            self.symbols.append(f"madeupword{i:04d}")
            i += 1
        self.index = {w: i for i, w in enumerate(self.symbols)}

    def __len__(self):
        return len(self.symbols)

    def encode(self, line):
        return [self.index.get(w, UNK) for w in line.split()] + [EOS]


def load_split(data_dir, split, sd, td):
    with open(f"{data_dir}/{split}.de") as fs, open(f"{data_dir}/{split}.en") as ft:
        src = [sd.encode(l) for l in fs]
        tgt = [td.encode(l) for l in ft]
    assert len(src) == len(tgt)
    return src, tgt


def make_batches(src, tgt, max_tokens, seed, epoch, bsz_mult=8):
    """fairseq LanguagePairDataset.ordered_indices + batch_by_size, then shuffle batches."""
    rng = np.random.RandomState(seed + epoch)
    sl = np.array([len(s) for s in src])
    tl = np.array([len(t) for t in tgt])
    idx = rng.permutation(len(src))
    idx = idx[np.argsort(tl[idx], kind="mergesort")]
    idx = idx[np.argsort(sl[idx], kind="mergesort")]
    ntok = np.maximum(sl, tl)
    batches, batch, lens = [], [], []
    for i in idx:
        lens.append(ntok[i])
        if batch and (len(batch) + 1) * max(lens) > max_tokens:
            k = max(bsz_mult * (len(batch) // bsz_mult), len(batch) % bsz_mult)
            batches.append(batch[:k])
            batch, lens = batch[k:], lens[k:]
        batch.append(i)
    if batch:
        batches.append(batch)
    rng.shuffle(batches)
    return batches


def collate(ids, src, tgt, device):
    B, S, T = len(ids), max(len(src[i]) for i in ids), max(len(tgt[i]) for i in ids)
    s = torch.full((B, S), PAD, dtype=torch.long)
    y = torch.full((B, T), PAD, dtype=torch.long)
    prev = torch.full((B, T), PAD, dtype=torch.long)
    for j, i in enumerate(ids):
        s[j, : len(src[i])] = torch.tensor(src[i])
        t = torch.tensor(tgt[i])
        y[j, : len(t)] = t
        prev[j, 0] = EOS
        prev[j, 1 : len(t)] = t[:-1]
    return s.to(device), prev.to(device), y.to(device)


# ---------------------------------------------------------------------------- model
def xavier_linear(din, dout, gain=1.0):
    m = nn.Linear(din, dout)
    nn.init.xavier_uniform_(m.weight, gain=gain)
    nn.init.zeros_(m.bias)
    return m


def ffn_linear(a, din, dout):
    """FFN projection. 'xavier' = original replication; 'fairseq' = plain nn.Linear defaults,
    as fairseq's TransformerEncoderLayer/DecoderLayer build fc1/fc2."""
    return xavier_linear(din, dout) if a.ffn_init == "xavier" else nn.Linear(din, dout)


def sinusoidal(n_pos, d):
    half = d // 2
    f = torch.exp(torch.arange(half, dtype=torch.float) * -(math.log(10000) / (half - 1)))
    a = torch.arange(n_pos, dtype=torch.float)[:, None] * f[None]
    return torch.cat([torch.sin(a), torch.cos(a)], 1)


class MHA(nn.Module):
    """kind='softmax': standard. kind='taylor2': EXTENSION (not in paper) - 2nd-order Taylor
    linear attention, weights w = 1 + s + s^2/2 with s = q.k/sqrt(hd), masked and row-normalised.
    Computed as an explicit n x n matrix (identical output to the linear-time form; sentences
    are short)."""

    def __init__(self, d, h, attn_drop, kind="softmax"):
        super().__init__()
        self.h, self.attn_drop, self.kind = h, attn_drop, kind
        g = 1 / math.sqrt(2)
        self.q, self.k, self.v = xavier_linear(d, d, g), xavier_linear(d, d, g), xavier_linear(d, d, g)
        self.o = xavier_linear(d, d)

    def forward(self, xq, xkv, key_pad, causal):
        B, Tq, D = xq.shape
        Tk, hd = xkv.shape[1], D // self.h
        q = self.q(xq).view(B, Tq, self.h, hd).transpose(1, 2)
        k = self.k(xkv).view(B, Tk, self.h, hd).transpose(1, 2)
        v = self.v(xkv).view(B, Tk, self.h, hd).transpose(1, 2)
        allow = ~key_pad[:, None, None, :]
        if causal:
            allow = allow & torch.ones(Tq, Tk, dtype=torch.bool, device=xq.device).tril()
        if self.kind == "softmax":
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=allow, dropout_p=self.attn_drop if self.training else 0.0)
        else:
            s = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
            w = (1.0 + s + 0.5 * s * s) * allow  # > 0 everywhere: ((s+1)^2 + 1) / 2
            w = w / w.sum(-1, keepdim=True).clamp_min(1e-9)
            out = F.dropout(w, self.attn_drop, self.training) @ v
        return self.o(out.transpose(1, 2).reshape(B, Tq, D))


class EncLayer(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.a = a
        self.attn = MHA(a.d, a.heads, a.attn_dropout, getattr(a, "attn", "softmax"))
        self.ln1 = nn.LayerNorm(a.d)
        self.fc1, self.fc2 = ffn_linear(a, a.d, a.ffn), ffn_linear(a, a.ffn, a.d)
        self.ln2 = nn.LayerNorm(a.d)

    def forward(self, x, pad, alpha):
        a, tr = self.a, self.training
        x = self.ln1(x + alpha * F.dropout(self.attn(x, x, pad, False), a.dropout, tr))
        h = F.dropout(F.relu(self.fc1(x)), a.relu_dropout, tr)
        return self.ln2(x + alpha * F.dropout(self.fc2(h), a.dropout, tr))


class DecLayer(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.a = a
        kind = getattr(a, "attn", "softmax")
        self.self_attn = MHA(a.d, a.heads, a.attn_dropout, kind)
        self.ln1 = nn.LayerNorm(a.d)
        self.cross_attn = MHA(a.d, a.heads, a.attn_dropout, kind)
        self.ln2 = nn.LayerNorm(a.d)
        self.fc1, self.fc2 = ffn_linear(a, a.d, a.ffn), ffn_linear(a, a.ffn, a.d)
        self.ln3 = nn.LayerNorm(a.d)

    def forward(self, y, tpad, mem, spad, alpha):
        a, tr = self.a, self.training
        y = self.ln1(y + alpha * F.dropout(self.self_attn(y, y, tpad, True), a.dropout, tr))
        y = self.ln2(y + alpha * F.dropout(self.cross_attn(y, mem, spad, False), a.dropout, tr))
        h = F.dropout(F.relu(self.fc1(y)), a.relu_dropout, tr)
        return self.ln3(y + alpha * F.dropout(self.fc2(h), a.dropout, tr))


class Seq2Seq(nn.Module):
    def __init__(self, a, n_src, n_tgt):
        super().__init__()
        self.a, self.L = a, a.L
        self.alpha = {"1": 1.0, "sqrtL": 1.0 / math.sqrt(a.L), "invL": 1.0 / a.L}[a.alpha]
        self.src_emb = nn.Embedding(n_src, a.d, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(n_tgt, a.d, padding_idx=PAD)  # shared with output projection
        for e in (self.src_emb, self.tgt_emb):
            nn.init.normal_(e.weight, 0, a.d ** -0.5)
            nn.init.zeros_(e.weight[PAD])
        n_unique = a.L if a.arch == "deep" else 1  # LOOPED: one layer, reused L times
        self.enc = nn.ModuleList(EncLayer(a) for _ in range(n_unique))
        self.dec = nn.ModuleList(DecLayer(a) for _ in range(n_unique))
        self.register_buffer("pos", sinusoidal(1026, a.d), persistent=False)

    def layer(self, stack, i):
        return stack[i if self.a.arch == "deep" else 0]

    def embed(self, tok, emb):
        pad = tok.eq(PAD)
        pos = self.pos[2 : tok.shape[1] + 2][None] * (~pad)[..., None]  # fairseq positions start at 2
        x = math.sqrt(self.a.d) * emb(tok) + pos
        return F.dropout(x, self.a.dropout, self.training), pad

    def encode(self, src, keep_layers=False):
        x, pad = self.embed(src, self.src_emb)
        outs = []
        for i in range(self.L):
            x = self.layer(self.enc, i)(x, pad, self.alpha)
            if keep_layers:
                outs.append(x)
        return x, pad, outs

    def decode(self, src, prev, keep_layers=False):
        """EXTENSION (--dec_cos): decoder pass that can keep every decoder layer/loop output."""
        mem, spad, _ = self.encode(src)
        y, tpad = self.embed(prev, self.tgt_emb)
        outs = []
        for i in range(self.L):
            y = self.layer(self.dec, i)(y, tpad, mem, spad, self.alpha)
            if keep_layers:
                outs.append(y)
        return y, tpad, outs

    def forward(self, src, prev):
        mem, spad, _ = self.encode(src)
        y, tpad = self.embed(prev, self.tgt_emb)
        for i in range(self.L):
            y = self.layer(self.dec, i)(y, tpad, mem, spad, self.alpha)
        return y @ self.tgt_emb.weight.t()


# ---------------------------------------------------------------------- measurement
@torch.no_grad()
def layer_cosines(model, probe_src, dropout=False):
    """Per encoder layer/loop: mean pairwise cosine between non-pad tokens (k != k'),
    averaged over the probe sentences. No grad; eval mode unless dropout=True (diagnostic)."""
    was_training = model.training
    model.train(dropout)
    _, pad, outs = model.encode(probe_src, keep_layers=True)
    keep = (~pad).float()
    n = keep.sum(1)
    res = []
    for x in outs:
        xn = F.normalize(x.double(), dim=-1)
        C = xn @ xn.transpose(1, 2)
        m = keep[:, :, None] * keep[:, None, :]
        off = (C * m).sum((1, 2)) - (C.diagonal(dim1=1, dim2=2) * keep).sum(1)
        res.append((off / (n * (n - 1))).mean().item())
    model.train(was_training)
    return res


@torch.no_grad()
def dec_layer_cosines(model, probe_src, probe_prev):
    """EXTENSION (--dec_cos): same metric as layer_cosines, but per DECODER layer/loop, on the
    probe's target-side decoder inputs (EOS + target[:-1]); eval mode, no grad."""
    was_training = model.training
    model.train(False)
    _, tpad, outs = model.decode(probe_src, probe_prev, keep_layers=True)
    keep = (~tpad).float()
    res = [_offdiag_cos(x.double(), keep) for x in outs]
    model.train(was_training)
    return res


def _offdiag_cos(x, keep):
    n = keep.sum(1)
    xn = F.normalize(x, dim=-1)
    C = xn @ xn.transpose(1, 2)
    m = keep[:, :, None] * keep[:, None, :]
    off = (C * m).sum((1, 2)) - (C.diagonal(dim1=1, dim2=2) * keep).sum(1)
    return (off / (n * (n - 1))).mean().item()


@torch.no_grad()
def layer_stats(model, probe_src):
    """DIAGNOSTIC (not in spec, only with --instrument). Last encoder layer, fixed probe:
    raw cosine and mean-centred cosine (centred per sentence over its non-pad tokens), each in
    eval mode and with dropout on; ||mean vector|| / mean token norm; norms of the last encoder
    layer's output LayerNorm gain and bias. Runs under fork_rng so the training RNG is untouched."""
    out = {}
    ids = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=ids):
        for drop in (False, True):
            was = model.training
            model.train(drop)
            _, pad, outs = model.encode(probe_src, keep_layers=True)
            model.train(was)
            x = outs[-1].double()
            keep = (~pad).double()
            n = keep.sum(1)
            mu = (x * keep[..., None]).sum(1) / n[:, None]
            xc = x - mu[:, None]
            tag = "drop" if drop else "nodrop"
            out[f"raw_{tag}"] = _offdiag_cos(x, keep)
            out[f"centred_{tag}"] = _offdiag_cos(xc, keep)
            tok_norm = (x.norm(dim=-1) * keep).sum(1) / n
            out[f"meanvec_ratio_{tag}"] = (mu.norm(dim=-1) / tok_norm).mean().item()
    last = model.layer(model.enc, model.L - 1)
    out["ln2_gain_norm"] = last.ln2.weight.norm().item()
    out["ln2_bias_norm"] = last.ln2.bias.norm().item()
    return out


REL_TOL = 1e-6  # eigenvalues below REL_TOL * lambda_max count as zero (rank deficiency)


def _eigvalsh(M):
    """GPU eigvalsh, falling back to LAPACK on CPU when cuSOLVER fails to converge
    (near-degenerate Gram matrices). Returns None if M is not finite."""
    if not torch.isfinite(M).all():
        return None
    try:
        return torch.linalg.eigvalsh(M)
    except Exception:
        return torch.from_numpy(np.linalg.eigvalsh(M.cpu().numpy())).to(M.device)


def spectrum_stats(x, keep):
    """EXTENSION (conditioning study). x: (B,T,d) token features, keep: (B,T) non-pad mask.
    Within-sentence: n x n Gram of unit-normalised tokens, G = 11^T-like when collapsed.
      rho        mean off-diagonal cosine
      kappa_eff  lambda_max / smallest NONZERO eigenvalue (rel. tol REL_TOL)
      lmin_rel   raw smallest eigenvalue / lambda_max (= 1/kappa if nothing is dropped)
      n_zero     eigenvalues counted as zero (rank deficiency)
      erank      exp(entropy of normalised eigenvalues), and erank / n
      kappa_theory  (1 + (n-1) rho) / (1 - rho): equal-cosine prediction
    Pooled: d x d second-moment matrix of all unit-normalised tokens in the probe."""
    x, keep = x.double(), keep.bool()
    per = {k: [] for k in ("rho", "kappa_eff", "lmin_rel", "n_zero", "erank", "erank_frac",
                           "kappa_theory")}
    toks = []
    for b in range(x.shape[0]):
        xs = F.normalize(x[b][keep[b]], dim=-1)
        toks.append(xs)
        n = xs.shape[0]
        if n < 2:
            continue
        ev = _eigvalsh(xs @ xs.T)
        if ev is None:
            return {"nonfinite": True}
        ev = ev.clamp_min(0)
        lmax = ev[-1]
        nz = ev > REL_TOL * lmax
        p = ev / ev.sum()
        rho = ((xs @ xs.T).sum() - n) / (n * (n - 1))
        per["rho"].append(rho.item())
        per["kappa_eff"].append((lmax / ev[nz].min()).item())
        per["lmin_rel"].append((ev[0] / lmax).item())
        per["n_zero"].append(int((~nz).sum()))
        er = torch.exp(-(p[p > 0] * p[p > 0].log()).sum()).item()
        per["erank"].append(er)
        per["erank_frac"].append(er / n)
        per["kappa_theory"].append(((1 + (n - 1) * rho) / (1 - rho)).item() if rho < 1 - 1e-12 else float("inf"))
    out = {f"sent_{k}_mean": float(np.mean(v)) for k, v in per.items() if k not in ("kappa_eff", "kappa_theory")}
    for k in ("kappa_eff", "kappa_theory"):  # heavy-tailed: report median and mean log10
        v = np.array(per[k])
        out[f"sent_{k}_median"] = float(np.median(v))
        out[f"sent_log10_{k}_mean"] = float(np.mean(np.log10(v))) if np.all(np.isfinite(v)) else float("inf")
    X = torch.cat(toks)
    ev = _eigvalsh(X.T @ X / X.shape[0])
    if ev is None:
        return {**out, "nonfinite": True}
    ev = ev.clamp_min(0)
    nz = ev > REL_TOL * ev[-1]
    p = ev / ev.sum()
    out["pool_kappa_eff"] = (ev[-1] / ev[nz].min()).item()
    out["pool_rank"] = int(nz.sum())
    out["pool_erank"] = torch.exp(-(p[p > 0] * p[p > 0].log()).sum()).item()
    out["pool_top_frac"] = (ev[-1] / ev.sum()).item()
    return out


@torch.no_grad()
def enc_spectrum(model, probe_src):
    """spectrum_stats of the last encoder layer, eval mode, under fork_rng."""
    ids = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=ids):
        was = model.training
        model.eval()
        _, pad, outs = model.encode(probe_src, keep_layers=True)
        model.train(was)
    return spectrum_stats(outs[-1], ~pad)


def lr_at(step, a):
    if step < a.warmup:
        return a.warmup_init_lr + step * (a.lr - a.warmup_init_lr) / a.warmup
    return a.lr * math.sqrt(a.warmup) / math.sqrt(step)


def run_name(a):
    name = f"{a.arch}_L{a.L}_a{a.alpha}"
    if getattr(a, "attn", "softmax") != "softmax":
        name += f"_{a.attn}"
    if getattr(a, "optim", "adam") != "adam":
        name += f"_{a.optim}_lr{a.lr:g}"
    return name


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ----------------------------------------------------------------------------- main
def init_check(a, sd, td, probe_src, device, probe_prev=None):
    out = os.path.join(a.out_dir, "init", "init_cosines.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        for arch in a.init_archs:
            for L in LS:
                for alpha in ALPHAS:
                    for seed in a.init_seeds:
                        b = argparse.Namespace(**{**vars(a), "arch": arch, "L": L, "alpha": alpha})
                        torch.manual_seed(seed)
                        model = Seq2Seq(b, len(sd), len(td)).to(device)
                        cos = layer_cosines(model, probe_src)
                        rec = {"arch": arch, "L": L, "alpha": alpha, "seed": seed, "cos": cos}
                        if probe_prev is not None:
                            rec["cos_dec"] = dec_layer_cosines(model, probe_src, probe_prev)
                        f.write(json.dumps(rec) + "\n")
                        print(arch, L, alpha, seed, f"last-layer cos {cos[-1]:.4f}", flush=True)


def diagnostics(a, sd, td, probe_src, device):
    """Why do our Fig. 1 curves differ from the paper's? (no training)
    1. step-0 cosine with dropout off/on, on the fixed probe and on the first training batch;
    2. unigram entropy of the target side = loss of a model that ignores the source."""
    out = os.path.join(a.out_dir, "diag")
    os.makedirs(out, exist_ok=True)
    src, tgt = load_split(a.data_dir, "train", sd, td)
    cnt = np.bincount(np.concatenate([np.array(t) for t in tgt]), minlength=len(td)).astype(float)
    p = cnt[cnt > 0] / cnt.sum()
    H = float(-(p * np.log(p)).sum())
    ent = {"unigram_entropy_nats": H, "unigram_entropy_bits": H / math.log(2),
           "ln_vocab": math.log(len(td)), "log2_vocab": math.log2(len(td))}
    with open(os.path.join(out, "unigram_entropy.json"), "w") as f:
        json.dump(ent, f, indent=1)
    print(json.dumps(ent), flush=True)

    train_src, _, _ = collate(make_batches(src, tgt, a.max_tokens, a.seed, 1)[0], src, tgt, device)
    summary = {}
    with open(os.path.join(out, "step0_cosines_modes.jsonl"), "w") as f:
        for arch in ARCHS:
            for L in LS:
                for alpha in ALPHAS:
                    for seed in a.init_seeds:
                        b = argparse.Namespace(**{**vars(a), "arch": arch, "L": L, "alpha": alpha})
                        torch.manual_seed(seed)
                        model = Seq2Seq(b, len(sd), len(td)).to(device)
                        for inp, x in (("probe", probe_src), ("train_batch", train_src)):
                            for drop in (False, True):
                                cos = layer_cosines(model, x, dropout=drop)
                                f.write(json.dumps({"arch": arch, "L": L, "alpha": alpha, "seed": seed,
                                                    "input": inp, "dropout": drop, "cos": cos}) + "\n")
                                summary.setdefault((arch, L, alpha, inp, drop), []).append(cos[-1])
    print("arch L alpha | last-layer step-0 cos (mean over seeds): "
          "probe/no-drop probe/drop train/no-drop train/drop")
    for arch in ARCHS:
        for alpha in ALPHAS:
            for L in LS:
                v = [np.mean(summary[(arch, L, alpha, i, d)])
                     for i in ("probe", "train_batch") for d in (False, True)]
                print(arch, L, alpha, "|", " ".join(f"{x:.3f}" for x in v), flush=True)


def train(a, sd, td, probe_src, device, probe_prev=None):
    torch.manual_seed(a.seed)
    model = Seq2Seq(a, len(sd), len(td)).to(device)
    one_enc, one_dec = n_params(EncLayer(a)), n_params(DecLayer(a))
    meta = {"run": run_name(a), "src_vocab": len(sd), "tgt_vocab": len(td),
            "params_total": n_params(model), "params_enc": n_params(model.enc),
            "params_dec": n_params(model.dec), "params_one_enc_layer": one_enc,
            "params_one_dec_layer": one_dec, "args": vars(a)}
    if a.arch == "looped":
        assert meta["params_enc"] == one_enc and meta["params_dec"] == one_dec, meta
    print(json.dumps(meta), flush=True)
    out_dir = os.path.join(a.out_dir, run_name(a))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)

    src, tgt = load_split(a.data_dir, "train", sd, td)
    if a.optim == "adam":
        opt = torch.optim.AdamW(model.parameters(), lr=a.warmup_init_lr, betas=(0.9, 0.98),
                                eps=1e-8, weight_decay=a.weight_decay)
    else:  # EXTENSION: plain SGD (conditioning study; Adam's preconditioning masks kappa)
        opt = torch.optim.SGD(model.parameters(), lr=a.warmup_init_lr, momentum=a.momentum,
                              weight_decay=a.weight_decay)
    V, eps = len(td), a.label_smoothing
    log = open(os.path.join(out_dir, "metrics.jsonl"), "w")
    rec0 = {"step": 0, "cos": layer_cosines(model, probe_src)}
    if probe_prev is not None:
        rec0["cos_dec"] = dec_layer_cosines(model, probe_src, probe_prev)
    if a.instrument:
        rec0["stats"] = layer_stats(model, probe_src)
    if a.spectrum:
        rec0["spec"] = enc_spectrum(model, probe_src)
    step, epoch, window = 0, 1, []
    model.train()
    while step < a.max_updates:
        for ids in make_batches(src, tgt, a.max_tokens, a.seed, epoch):
            s, prev, y = collate(ids, src, tgt, device)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, a)
            lprobs = F.log_softmax(model(s, prev).float(), -1).view(-1, V)
            yf = y.view(-1)
            m = yf.ne(PAD)
            lp = lprobs[m]
            nll = -lp.gather(1, yf[m][:, None]).sum()
            smooth = -lp.sum()
            eps_i = eps / (V - 1)
            loss = (1.0 - eps - eps_i) * nll + eps_i * smooth
            ntok = m.sum()
            opt.zero_grad(set_to_none=True)
            (loss / ntok).backward()
            opt.step()
            window.append((nll / ntok).item())
            step += 1
            if not math.isfinite(window[-1]):  # diverged (e.g. SGD lr too high): record and stop
                log.write(json.dumps({"step": step, "diverged": True, "train_nll": None}) + "\n")
                log.flush()
                print(f"step {step} DIVERGED (non-finite loss), stopping", flush=True)
                break
            if step == 1:
                rec0["train_nll"] = window[0]
                log.write(json.dumps(rec0) + "\n")
                log.flush()
            if step % a.log_every == 0:
                rec = {"step": step, "cos": layer_cosines(model, probe_src),
                       "train_nll": float(np.mean(window[-a.log_every:]))}
                if probe_prev is not None:
                    rec["cos_dec"] = dec_layer_cosines(model, probe_src, probe_prev)
                if a.instrument:
                    rec["stats"] = layer_stats(model, probe_src)
                    if step in (4000, 6000, 10000):
                        torch.save(model.state_dict(), os.path.join(out_dir, f"ckpt_{step}.pt"))
                if a.spectrum:
                    rec["spec"] = enc_spectrum(model, probe_src)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(f"step {step} nll {rec['train_nll']:.3f} last-cos {rec['cos'][-1]:.3f}"
                      + (f" last-dec-cos {rec['cos_dec'][-1]:.3f}" if "cos_dec" in rec else ""), flush=True)
                window = []
            if step >= a.max_updates:
                break
        if window and not math.isfinite(window[-1]):
            break
        epoch += 1
    log.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=ARCHS, default="deep")
    p.add_argument("--L", type=int, default=6)
    p.add_argument("--alpha", choices=ALPHAS, default="1")
    p.add_argument("--data_dir", default="data/iwslt14.tokenized.de-en")
    p.add_argument("--out_dir", default="results")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--d", type=int, default=512)
    p.add_argument("--ffn", type=int, default=2048)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--attn_dropout", type=float, default=0.1)
    p.add_argument("--relu_dropout", type=float, default=0.1)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=7e-4)
    p.add_argument("--warmup", type=int, default=6000)
    p.add_argument("--warmup_init_lr", type=float, default=1e-7)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--max_tokens", type=int, default=4096)
    p.add_argument("--max_updates", type=int, default=10000)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--probe_size", type=int, default=64)
    p.add_argument("--ffn_init", choices=["xavier", "fairseq"], default="xavier",
                   help="fairseq = nn.Linear defaults for fc1/fc2 (fidelity check)")
    p.add_argument("--attn", choices=["softmax", "taylor2"], default="softmax",
                   help="EXTENSION: taylor2 = 2nd-order Taylor linear attention")
    p.add_argument("--optim", choices=["adam", "sgd"], default="adam")
    p.add_argument("--momentum", type=float, default=0.0, help="SGD only")
    p.add_argument("--spectrum", action="store_true",
                   help="EXTENSION: log last-encoder-layer Gram spectrum (kappa, eff. rank) per log step")
    p.add_argument("--init_archs", nargs="+", choices=ARCHS, default=ARCHS)
    p.add_argument("--init_only", action="store_true", help="step-0 cosines, all configs, seeds 0-4")
    p.add_argument("--init_seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--diag", action="store_true", help="paper-mismatch diagnostics, no training")
    p.add_argument("--dec_cos", action="store_true",
                   help="EXTENSION: also log per-decoder-layer token cosine ('cos_dec'), probe = same 64 "
                        "validation pairs, decoder input = EOS + target[:-1]")
    p.add_argument("--instrument", action="store_true",
                   help="DIAGNOSTIC: extra last-layer stats per log step + checkpoints at 4k/6k/10k")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sd = Dictionary(f"{a.data_dir}/train.de")
    td = Dictionary(f"{a.data_dir}/train.en")
    vsrc, vtgt = load_split(a.data_dir, "valid", sd, td)
    probe_src, probe_prev, _ = collate(list(range(a.probe_size)), vsrc, vtgt, device)  # probe_src unchanged vs. before
    if not a.dec_cos:
        probe_prev = None
    if a.diag:
        diagnostics(a, sd, td, probe_src, device)
    elif a.init_only:
        init_check(a, sd, td, probe_src, device, probe_prev)
    else:
        train(a, sd, td, probe_src, device, probe_prev)


if __name__ == "__main__":
    main()
