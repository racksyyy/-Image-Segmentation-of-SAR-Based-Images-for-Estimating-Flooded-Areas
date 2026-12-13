import os, re, glob, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

IN_DIR  = "exp_loss_plots"       # where your old plots are
OUT_DIR = "fixed_loss_plots"
OLD_YMAX = 0.5                   # the hard-coded plt.ylim(0.0, 0.5)
os.makedirs(OUT_DIR, exist_ok=True)


# ------------------------------------------------------------------ #
# Auto-scaled plot
# ------------------------------------------------------------------ #
def plot_losses(name, train, val):
    train, val = np.asarray(train, float), np.asarray(val, float)
    epochs = np.arange(1, len(train) + 1)
    top = max(train.max(), val.max())
    bot = min(train.min(), val.min())
    pad = 0.15 * ((top - bot) if top > bot else top)
    ylo, yhi = max(0.0, bot - pad), top + pad

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, train, label="Train Loss", color="#1f77b4", lw=2, marker="o", ms=4)
    ax.plot(epochs, val,   label="Val Loss",   color="#ff7f0e", lw=2, marker="o", ms=4)
    b = int(np.argmin(val))
    ax.scatter([epochs[b]], [val[b]], s=120, facecolors="none", edgecolors="green",
               linewidths=2, zorder=5, label=f"Best val ({val[b]:.4f}, ep {epochs[b]})")
    ax.set_ylim(ylo, yhi)
    ax.set_xlim(0.5, len(epochs) + 0.5)
    ax.set_xticks(epochs if len(epochs) <= 25 else np.linspace(1, len(epochs), 10, dtype=int))
    ax.set_xlabel("Epochs"); ax.set_ylabel("Loss")
    ax.set_title(f"{name.upper()} Loss Convergence")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend()
    fig.savefig(os.path.join(OUT_DIR, f"{name.lower()}_loss_plot.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    np.savetxt(os.path.join(OUT_DIR, f"{name.lower()}_losses.csv"),
               np.c_[epochs, train, val], delimiter=",",
               header="epoch,train_loss,val_loss", comments="")


# ------------------------------------------------------------------ #
# Helpers for reading the old PNG
# ------------------------------------------------------------------ #
def groups(idx):
    """Split sorted indices into contiguous runs -> list of (start, end)."""
    if len(idx) == 0:
        return []
    out, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i != p + 1:
            out.append((s, p)); s = i
        p = i
    out.append((s, p))
    return out


def find_frame(img):
    H, W, _ = img.shape
    dark = img.sum(2) < 150
    cols, rows = dark.sum(0), dark.sum(1)
    cc = groups(np.where((cols > 0.4 * H) & (cols < 0.97 * H))[0])
    rr = groups(np.where((rows > 0.4 * W) & (rows < 0.97 * W))[0])
    left, right = (cc[0][0] + cc[0][1]) / 2, (cc[-1][0] + cc[-1][1]) / 2
    top, bottom = (rr[0][0] + rr[0][1]) / 2, (rr[-1][0] + rr[-1][1]) / 2
    return left, right, top, bottom, rr[-1][1], dark


def detect_epochs(img, left, right, bottom_end, dark):
    """Infer epoch count from x tick spacing (x range is [-0.05(N-1), 1.05(N-1)])."""
    H = img.shape[0]
    row = int(bottom_end + max(4, 0.006 * H))
    cols = np.where(dark[row, int(left) - 3:int(right) + 4])[0] + int(left) - 3
    ticks = np.array([(a + b) / 2 for a, b in groups(cols)])
    if len(ticks) < 2:
        return None, []
    s_px = np.median(np.diff(ticks))
    Wd = right - left
    K = Wd / (1.1 * s_px)
    x0 = left + 0.05 / 1.1 * Wd
    cands = []
    for step in (1, 2, 5, 10, 20):
        n = K * step
        r = round(n)
        if abs(n - r) < 0.25 and 1 <= r <= 59:
            expect_T = int(np.floor(1.05 * r / step + 1e-9)) + 1
            if expect_T == len(ticks) and abs(ticks.min() - x0) < 0.02 * Wd:
                cands.append(r + 1)
    # FIX 1: take the LARGER candidate (collapse_if_redundant removes fake points later)
    return (max(cands) if cands else None), sorted(set(cands))


def digitize(img, n, left, right, top, bottom):
    Wd, Hd = right - left, bottom - top
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    blue   = (b > 180) & (r < 90) & (g < 90)
    orange = (r > 220) & (g > 120) & (g < 200) & (b < 90)
    # remove legend (top-right of axes)
    for m in (blue, orange):
        m[int(top):int(top + 0.30 * Hd), int(left + 0.75 * Wd):] = False

    span = n - 1
    xmin, xmax = -0.05 * span, 1.05 * span
    y0, y1 = int(top) + 4, int(bottom) - 2

    def extract(mask):
        vals, cnts = [], []
        for e in range(n):
            px = int(round(left + (e - xmin) / (xmax - xmin) * Wd))
            sub = mask[y0:y1, max(px - 3, 0):px + 4].sum(axis=1).astype(float)
            c = sub.sum()
            cnts.append(c)
            if c == 0:
                vals.append(np.nan)
            else:
                y = (np.arange(len(sub)) * sub).sum() / c + y0
                vals.append((bottom - y) / Hd * OLD_YMAX)
        v, cnts = np.array(vals), np.array(cnts)
        med = np.median(cnts[cnts > 0]) if (cnts > 0).any() else 0
        v[cnts < 0.35 * med] = np.nan          # line mostly hidden under the other one
        idx = np.arange(n); ok = ~np.isnan(v)
        return np.interp(idx, idx[ok], v[ok])  # fill hidden points

    return extract(blue), extract(orange)


# FIX 2: collapse fake extra points
def collapse_if_redundant(train, val, tol):
    """If the odd-index samples are just midpoints of their neighbours for BOTH
    curves, the plot really had (n+1)/2 epochs, so keep only the even samples."""
    train, val = np.asarray(train), np.asarray(val)
    while len(train) >= 5 and len(train) % 2 == 1:
        redundant = True
        for v in (train, val):
            mid = (v[0:-2:2] + v[2::2]) / 2
            if np.max(np.abs(v[1:-1:2] - mid)) > tol:
                redundant = False
                break
        if not redundant:
            break
        train, val = train[::2], val[::2]
    return train, val


# ------------------------------------------------------------------ #
# Main
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default=IN_DIR)
    ap.add_argument("--override", nargs="*", default=[],
                    help="only if auto-detect fails/warns, e.g. exp03_foo=22")
    a = ap.parse_args()
    over = dict(o.split("=") for o in a.override)

    files = sorted(glob.glob(os.path.join(a.in_dir, "*_loss_plot.png")))
    if not files:
        raise SystemExit(f"No *_loss_plot.png found in '{a.in_dir}'")

    ok = 0
    for f in files:
        name = re.sub(r"_loss_plot\.png$", "", os.path.basename(f), flags=re.I)
        try:
            img = np.array(Image.open(f).convert("RGB")).astype(int)
            left, right, top, bottom, bend, dark = find_frame(img)
            if name in over:
                n = int(over[name])
            else:
                n, cands = detect_epochs(img, left, right, bend, dark)
                if n is None:
                    print(f"[!] {name}: could not detect epochs -> rerun with --override {name}=N")
                    continue
                if len(cands) > 1:
                    print(f"[?] {name}: ambiguous epoch count {cands}, used {n}. "
                          f"Check the x-axis label and use --override {name}=N if wrong")
            train, val = digitize(img, n, left, right, top, bottom)
            # FIX 3: drop fake points unless the user forced a count
            if name not in over:
                tol = 1.5 * OLD_YMAX / (bottom - top)   # about 1.5 pixels in loss units
                train, val = collapse_if_redundant(train, val, tol)
            n = len(train)
            plot_losses(name, train, val)
            print(f"[+] {name}: {n} epochs, best val ~ {val.min():.4f}")
            ok += 1
        except Exception as ex:
            print(f"[!] {name}: failed ({ex})")
    print(f"\nDone: rescaled {ok}/{len(files)} plots into '{OUT_DIR}/'")