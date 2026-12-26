"""Figures of the revised manuscript (R1). One PNG per sub-figure, no in-image titles."""
import sys, json, math, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "code")
import system as S
OUT = "figs/"
W = "work/"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.3, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "savefig.dpi": 300, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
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


G6 = json.load(open(W + "gpu_results_part6.json"))
fig, ax = plt.subplots(figsize=W2)
errs = [0.5, 1, 1.5, 2, 3, 5]
for nm in ["LoRa", "PS-ICS", "SSK-PS-ICS", "LC-32", "PGL-32", "SSK-PGL-16"]:
    y = [G6[f"E2H|SF12|{nm}|eph{e:g}"]["req_ebn0_db"] for e in errs]
    y = [v if v is not None else np.nan for v in y]
    ax.plot(errs, y, "-", marker=MK[nm], ms=3.5, color=COL[nm], label=LBL.get(nm, nm) if "LBL" in globals() else nm)
ax.set(xlabel="Doppler-rate pre-compensation error (%)", ylabel=r"required $E_b/N_0$ (dB)"); ax.set_xticks(errs)
ax.set_xticklabels(["0.5", "1", "1.5", "2", "3", "5"]); ax.set_ylim(2.5, 22)
ax.legend(frameon=False, fontsize=5.8, ncol=2, loc="upper left")
save(fig, "f06b")
