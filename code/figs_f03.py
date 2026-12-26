# Fig. 3: coupling profiles |T^{(j,i)}_{l0}| (perfect-shuffle branch j, LoRa pattern i), SF8
import sys, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def perfect_shuffle(B): return np.r_[np.arange(0, B, 2), np.arange(1, B, 2)]
def interleave(x, p):
    B = len(p); Q = len(x) // B; y = np.empty_like(x)
    for b in range(B): y[b*Q:(b+1)*Q] = x[p[b]*Q:(p[b]+1)*Q]
    return y
def deinterleave(y, p):
    B = len(p); Q = len(y) // B; x = np.empty_like(y)
    for b in range(B): x[p[b]*Q:(p[b]+1)*Q] = y[b*Q:(b+1)*Q]
    return x
def profile(SF, p):
    N = 2**SF; n = np.arange(N); c = np.exp(1j*np.pi*n**2/N)
    x = c.copy()                                  # LoRa pattern i, symbol 0
    z = np.fft.fft(deinterleave(x, p) * np.conj(c)) / N   # perfect-shuffle branch j
    return np.abs(z)
OUT = sys.argv[1] if len(sys.argv) > 1 else "figs/"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "savefig.dpi": 300, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "mathtext.fontset": "dejavuserif"})
SF = 8; N = 256; C3 = {4: "#eb6834", 8: "#1baf7a", 16: "#8a5cd6"}
for B, nm in ((4, "a"), (8, "b"), (16, "c")):
    fig, ax = plt.subplots(figsize=(2.3, 1.55))
    t = profile(SF, perfect_shuffle(B)); l = np.arange(N)
    ax.vlines(l, 0, t, color=C3[B], lw=0.8); ax.axhline(2 / B, color="k", ls=":", lw=0.8)
    print("B", B, "rho_max", round(t.max(), 3))
    ax.set_ylim(0, 0.55); ax.set(xlabel="bin index $l$", ylabel=r"$|T^{(j,i)}_{l0}|$"); ax.set_xticks([0, 64, 128, 192, 255])
    fig.tight_layout(pad=0.3); fig.savefig(OUT + f"f03{nm}.png", bbox_inches="tight", pad_inches=0.02); plt.close(fig)
