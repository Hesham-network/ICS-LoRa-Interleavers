import sys, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import icss_lib as L
OUT = sys.argv[1] if len(sys.argv) > 1 else "figs/"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "savefig.dpi": 600, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "lines.linewidth": 1.2, "mathtext.fontset": "dejavuserif"})
def save(fig, name):
    fig.tight_layout(pad=0.3); fig.savefig(OUT + name + ".png", bbox_inches="tight", pad_inches=0.02); plt.close(fig)
def finst(k, N, perm=None, OS=8):
    Mm = N * OS; t = np.arange(Mm) / Mm; f = ((k / N + t) % 1.0) - 0.5
    if perm is not None:
        Q = Mm // len(perm); f = np.concatenate([f[b * Q:(b + 1) * Q] for b in perm])
    return t, f
C1 = {1: "#2a78d6", 4: "#eb6834", 8: "#1baf7a"}
for perm, B, nm in [(None, 1, "a"), ([0, 2, 1, 3], 4, "b"), ([0, 2, 4, 6, 1, 3, 5, 7], 8, "c")]:
    fig, ax = plt.subplots(figsize=(2.3, 1.39))
    t, f = finst(32, 128, perm); ax.plot(t, f * 125, ".", ms=0.8, color=C1[B]); ax.set_ylim(-70, 70)
    ax.set(xlabel=r"time $t/T_s$", ylabel="frequency (kHz)")
    for b in range(1, B): ax.axvline(b / B, color="0.6", lw=0.4)
    save(fig, f"f01{nm}")
passes = {th: L.leo_pass(theta_max_deg=th, dt=1.0) for th in (90, 45)}
spec = [("elev", "elevation (deg)", "#2a78d6", lambda P: P["elev"]),
        ("snr", "average SNR (dB)", "#2a78d6", lambda P: L.snr_db_link(P["d"], P["fc"])),
        ("fd", "Doppler shift (kHz)", "#eb6834", lambda P: P["fD"] / 1e3),
        ("fdr", "Doppler rate (Hz/s)", "#eb6834", lambda P: P["fDdot"])]
for k, (key, yl, c, fn) in enumerate(spec):
    fig, ax = plt.subplots(figsize=(1.72, 1.38))
    for th, ls in [(90, "-"), (45, "--")]:
        P = passes[th]; ax.plot(P["t"], fn(P), ls, color=c, label=rf"$\theta_{{\max}}={th}^\circ$")
    ax.set(xlabel="time in pass (s)", ylabel=yl); ax.set_xticks([0, 200, 400])
    ax.tick_params(labelsize=6.5); ax.xaxis.label.set_size(7); ax.yaxis.label.set_size(7)
    if key == "elev": ax.set_ylim(0, 98); ax.set_yticks([0, 30, 60, 90])
    if key == "snr": ax.set_ylim(-22, -9)
    if key == "fd": ax.set_ylim(-24, 30); ax.legend(frameon=False, fontsize=5.6, loc="upper right", handlelength=1.6)
    if key == "fdr": ax.set_ylim(-300, 30)
    save(fig, f"f02{'abcd'[k]}")
