#!/usr/bin/env python3
"""arch.png: schematic of the deep (unlooped) vs looped Post-LN encoder-decoder in train.py."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

GREEN, DGREEN, BLUE = "#a8dc9a", "#1a8a1a", "#5ab4f0"
BW, BH = 3.2, 0.55  # box width / height


def box(ax, x, y, text, fc="white", ec="black", tc="black", h=BH, w=BW, fs=10, lw=1.6):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=lw, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=tc, zorder=4)


def arrow(ax, x0, y0, x1, y1, color="black", lw=1.6, head=True):
    ax.annotate("", (x1, y1), (x0, y0), zorder=2,
                arrowprops=dict(arrowstyle="-|>" if head else "-", color=color, lw=lw,
                                shrinkA=0, shrinkB=0, mutation_scale=14))


def line(ax, xs, ys, color="black", lw=1.6):
    ax.plot(xs, ys, color=color, lw=lw, zorder=2, solid_capstyle="butt")


def plus(ax, x, y):
    ax.add_patch(Circle((x, y), 0.2, fc="white", ec="black", lw=1.6, zorder=3))
    ax.text(x, y, "+", ha="center", va="center", fontsize=13, zorder=4)


def frame(ax, x, y0, y1, looped):
    w = BW + 1.0
    if not looped:  # stacked copies behind = L distinct layers
        for k in (2, 1):
            ax.add_patch(FancyBboxPatch((x - w / 2 + 0.15 * k, y0 + 0.15 * k), w, y1 - y0,
                                        boxstyle="round,pad=0,rounding_size=0.3",
                                        fc="#cfe9c8", ec="#6a9a60", lw=1.2, zorder=0))
    ax.add_patch(FancyBboxPatch((x - w / 2, y0), w, y1 - y0, boxstyle="round,pad=0,rounding_size=0.3",
                                fc=GREEN, ec="black", lw=1.6, zorder=1))


def sublayer(ax, x, y_in, y_box, label, fc="#555555", tc="white", h=BH):
    """Sublayer box, x + alpha*f(x), then post-LN. Returns y of the LayerNorm output."""
    box(ax, x, y_box, label, fc=fc, tc=tc, h=h)
    arrow(ax, x, y_in, x, y_box - h / 2)
    yp = y_box + h / 2 + 0.45
    arrow(ax, x, y_box + h / 2, x, yp - 0.2)
    ax.text(x - 0.12, (y_box + h / 2 + yp - 0.2) / 2, "×α", ha="right", va="center", fontsize=9,
            color=DGREEN, fontweight="bold")
    plus(ax, x, yp)
    sx = x + 1.85  # residual skip
    line(ax, [x, sx, sx], [y_in + 0.12, y_in + 0.12, yp])
    arrow(ax, sx, yp, x + 0.2, yp)
    yl = yp + 0.65
    arrow(ax, x, yp + 0.2, x, yl - BH / 2)
    box(ax, x, yl, "LayerNorm", ec=BLUE, lw=2.2)
    return yl + BH / 2


def loop(ax, x_side, y0, y1, x_in, side):
    """Green loop: from top of layer back to its input, on the given side."""
    line(ax, [x_in, x_side, x_side], [y1, y1, y0], color=DGREEN, lw=4)
    arrow(ax, x_side, y0, x_in + (0.12 if side > 0 else -0.12), y0, color=DGREEN, lw=4)


def panel(ax, looped, title):
    ax.set_xlim(-1.2, 11.8)
    ax.set_ylim(-0.4, 13.7)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=17, fontweight="bold", color=DGREEN if looped else "black", pad=4)
    ex, dx = 2.6, 8.0

    # ---------------- encoder
    ax.text(ex, 0.0, "Source tokens (De)", ha="center", va="center", fontsize=10, family="monospace")
    arrow(ax, ex, 0.25, ex, 0.8)
    box(ax, ex, 1.25, "Token embedding ×√d\n+ sinusoidal positions", h=0.85)
    e0, e1 = 2.25, 7.95
    frame(ax, ex, e0, e1, looped)
    arrow(ax, ex, 1.68, ex, e0 + 0.1)
    ax.text(ex, e0 + 0.15, "Encoder layer", ha="center", va="bottom", fontsize=9, style="italic")
    y = sublayer(ax, ex, e0 + 0.1, e0 + 1.1, "Multi-head\nself-attention", h=0.75)
    y = sublayer(ax, ex, y, y + 0.75, "Feed forward\n512→2048→512, ReLU", fc="#d6d6d6", tc="black", h=0.7)
    arrow(ax, ex, y, ex, e1 + 0.6)
    ax.text(ex + 0.15, e1 + 0.4, "encoder output", ha="left", va="center", fontsize=9)

    # ---------------- decoder
    ax.text(dx, 0.0, "Target tokens (En, shifted)", ha="center", va="center", fontsize=10, family="monospace")
    arrow(ax, dx, 0.25, dx, 0.8)
    box(ax, dx, 1.25, "Token embedding ×√d\n+ sinusoidal positions", h=0.85)
    d0 = 2.25
    yd = d0 + 0.1
    d1 = d0 + 0.1 + 3 * 2.55 + 0.25
    frame(ax, dx, d0, d1, looped)
    arrow(ax, dx, 1.68, dx, d0 + 0.1)
    ax.text(dx, d0 + 0.15, "Decoder layer", ha="center", va="bottom", fontsize=9, style="italic")
    y = sublayer(ax, dx, yd, yd + 1.0, "Masked multi-head\nself-attention", h=0.75)
    y_cross = y + 0.75
    y = sublayer(ax, dx, y, y_cross, "Multi-head\ncross-attention", h=0.75)
    y = sublayer(ax, dx, y, y + 0.75, "Feed forward\n512→2048→512, ReLU", fc="#d6d6d6", tc="black", h=0.7)
    # encoder output -> cross attention
    mx = dx - BW / 2 - 0.85
    line(ax, [ex, ex, mx, mx], [e1 + 0.6, e1 + 0.9, e1 + 0.9, y_cross])
    arrow(ax, mx, y_cross, dx - BW / 2, y_cross)
    # output head
    arrow(ax, dx, y, dx, d1 + 0.55)
    box(ax, dx, d1 + 1.0, "Linear output\n(tied to target embedding)", h=0.85)
    arrow(ax, dx, d1 + 1.43, dx, d1 + 2.0)
    ax.text(dx, d1 + 2.2, "next-token logits (6,632)", ha="center", va="bottom", fontsize=10,
            family="monospace")

    # ---------------- deep vs looped
    if looped:
        loop(ax, ex - BW / 2 - 0.95, e0 - 0.25, e1 + 0.25, ex, -1)
        loop(ax, dx + BW / 2 + 0.95, d0 - 0.25, d1 + 0.25, dx, 1)
        for x, ylab in ((ex - BW / 2 - 0.95, (e0 + e1) / 2), (dx + BW / 2 + 0.95, (d0 + d1) / 2)):
            ax.text(x, ylab, "repeat L× with\nsame weights", ha="center", va="center", fontsize=10,
                    fontweight="bold", color=DGREEN, rotation=90,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=DGREEN, lw=2))
        note = "1 encoder layer + 1 decoder layer, each applied L times\n15.3M params for every L"
    else:
        for x, (a, b) in ((ex - BW / 2 - 0.7, (e0, e1)), (dx + BW / 2 + 1.35, (d0, d1))):
            ax.text(x, (a + b) / 2, "L × distinct layers", ha="center", va="center", fontsize=12,
                    fontweight="bold", rotation=90)
        note = "L encoder layers + L decoder layers, each with its own weights\n52M params at L=6, 184M at L=24"
    ax.text(5.3, 13.6, note, ha="center", va="top", fontsize=11)


fig, axs = plt.subplots(1, 2, figsize=(18, 10.5))
panel(axs[0], False, "Deep (unlooped)")
panel(axs[1], True, "Looped")
fig.suptitle("Post-LN encoder–decoder Transformer (train.py), IWSLT'14 De→En", fontsize=19, fontweight="bold")
fig.text(0.5, 0.015, r"d = 512,  4 heads,  FFN 2048,  L ∈ {6, 8, 12, 24},  "
         r"residual scaling α ∈ {1, 1/√L, 1/L}:  x ← LayerNorm(x + α·f(x))",
         ha="center", fontsize=13)
fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.05, wspace=0.03)
fig.savefig("plots/arch.png", dpi=150)
