"""Figures of the revised manuscript (R1). One PNG per sub-figure, no in-image titles."""
import sys, json, math, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "code")
import system as S
OUT = "figs/"
W = "work/"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.3, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "savefig.dpi": 600, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
                     "lines.linewidth": 1.2, "mathtext.fontset": "dejavuserif"})
def save(fig, name):
    fig.tight_layout(pad=0.3); fig.savefig(OUT + name + ".png", bbox_inches="tight", pad_inches=0.02); plt.close(fig); print("saved", name)
W2 = (3.4, 2.3)
COL = {"LoRa": "k", "ICS": "#eb6834", "SSK": "#b07aa1", "PS-ICS": "#f2a541", "SSK-ICS": "#9c755f", "SSK-PS-ICS": "#2a78d6",
       "OPT-4": "#76b7b2", "OPT-8": "#59a14f", "EICS": "#e15759", "LC-32": "#8a5cd6", "PGL-32": "#1baf7a", "SSK-PGL-16": "#0b6e4f"}
MK = {"LoRa": "o", "ICS": "v", "SSK": "<", "PS-ICS": ">", "SSK-ICS": "^", "SSK-PS-ICS": "s", "OPT-4": "P", "OPT-8": "X",
      "EICS": "D", "LC-32": "d", "PGL-32": "*", "SSK-PGL-16": "h"}
KS = S.KSIZE
T4 = json.load(open(W + "table4_new.json")); A = json.load(open(W + "t22a.json"))
G1 = json.load(open(W + "gpu_results_part1.json")); G2 = json.load(open(W + "gpu_results_part2.json")); G3 = json.load(open(W + "gpu_results_part3.json"))

# ---------------- Fig. 8: pass level
P3 = json.load(open(W + "phase3.json")); P3b = json.load(open(W + "phase3b.json"))
# (a) best SF: delivered payload per pass versus SF, 51 B, overhead pass, eta 0.05, uncoded and coded, rule99
fig, ax = plt.subplots(figsize=W2)
for nm in ["LoRa", "SSK-PS-ICS", "PGL-32"]:
    for c, ls in (("u", "--"), ("c", "-")):
        y = [P3b[f"DEC|SF{s}|{nm}|D51|eta0.05|th90|{c}"]["r99_every"][0] / 1e3 for s in range(7, 13)]
        ax.plot(range(7, 13), y, ls, marker=MK[nm], ms=3.5, color=COL[nm], label=f"{nm}, {'coded' if c == 'c' else 'uncoded'}")
ax.set(xlabel="spreading factor", ylabel="delivered payload (kbit/pass)"); ax.legend(frameon=False, fontsize=5.5, ncol=1, handlelength=2.8)
save(fig, "f08a")
# (b) eta sweep: gain over LoRa (%), SF10, 20 B and 51 B, uncoded rule99
fig, ax = plt.subplots(figsize=W2)
etas = [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
for nm in ["SSK-PS-ICS", "EICS", "PGL-32"]:
    for grp, ls in (("eta", "--"), ("eta51", "-")):
        g = [100 * (P3[f"SENS|{grp}|{nm}|{e}"]["r99_every"][0] / P3[f"SENS|{grp}|LoRa|{e}"]["r99_every"][0] - 1) for e in etas]
        ax.plot(range(len(etas)), g, ls, marker=MK[nm], ms=3.5, color=COL[nm], label=f"{'EICS-style' if nm == 'EICS' else nm}, {'51' if grp == 'eta51' else '20'} B")
ax.set_xticks(range(len(etas))); ax.set_xticklabels([str(e) for e in etas])
ax.axhline(0, color="k", lw=0.7); ax.set(xlabel=r"residual Doppler-rate fraction $\eta$", ylabel="gain over LoRa (%)")
ax.legend(frameon=False, fontsize=5.5, ncol=1, loc="upper left", handlelength=2.8)
save(fig, "f08b")
# (c) altitude and (d) maximum elevation: gain over LoRa (%), SF10, 20 B
for grp, vals, xl, nm_ in (("alt", [400, 550, 800, 1200], "orbit altitude (km)", "c"), ("elev", [20, 30, 45, 60, 90], r"maximum elevation $\theta_{\max}$ (deg)", "d")):
    fig, ax = plt.subplots(figsize=W2)
    for nm in ["SSK-PS-ICS", "EICS", "PGL-32"]:
        g = [100 * (P3[f"SENS|{grp}|{nm}|{v}"]["r99_every"][0] / P3[f"SENS|{grp}|LoRa|{v}"]["r99_every"][0] - 1) for v in vals]
        ax.plot(vals, g, "-", marker=MK[nm], ms=3.5, color=COL[nm], label=("EICS-style" if nm == "EICS" else nm))
    ax.axhline(0, color="k", lw=0.7); ax.set(xlabel=xl, ylabel="gain over LoRa (%)"); ax.legend(frameon=False, fontsize=5.8)
    save(fig, f"f08{nm_}")
