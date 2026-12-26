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

LBL={"OPT-4":"SO-4","OPT-8":"SO-8","EICS":"EICS-style"}
# ---------------- Fig. 4: Eb/N0 versus spectral efficiency (equal-spectral-efficiency baseline), SER 1e-3 (MC) and 1e-5 (engine)
for tg, key, nm_ in ((1e-3, "1e3", "a"), (1e-5, "1e5", "b")):
    fig, ax = plt.subplots(figsize=W2)
    xs = [A[f"LORA|SF{s}"]["bpsHz"] for s in range(5, 13)]; ys = [A[f"LORA|SF{s}"][f"eb_{key}"] for s in range(5, 13)]
    ax.plot(xs, ys, "-", color="0.35", lw=1.0, label="LoRa SF5–SF12")
    for s, x, y in zip(range(5, 13), xs, ys):
        ax.annotate(f"SF{s}", (x, y), textcoords="offset points", xytext=(0, -9 if s % 2 else 4), fontsize=5.5, ha="center", color="0.35")
    for SF in (7, 10):
        for nm in ["ICS", "SSK", "PS-ICS", "SSK-ICS", "SSK-PS-ICS", "OPT-8", "EICS", "LC-32", "PGL-32", "SSK-PGL-16"]:
            beta = SF + math.log2(KS[nm]); x = beta / 2**SF
            if tg == 1e-3:
                pref = "E1|SF7" if SF == 7 else "E3|SF10"
                y = G1[f"{pref}|{nm}|eps=0.00|kap=0.0000"]["req_ebn0_db"]
            else:
                y = T4[nm][f"SF{SF}"]["eng1e-05"]
            ax.plot(x, y, MK[nm], color=COL[nm], ms=5 if nm != "PGL-32" else 7, mfc="none" if nm in ("ICS", "SSK", "SSK-ICS", "EICS") else COL[nm],
                    label=LBL.get(nm,nm) if SF == 7 else None, lw=0)
    ax.set_xscale("log"); ax.set(xlabel=r"nominal spectral efficiency $\beta/N$ (b/s/Hz)", ylabel=r"$E_b/N_0$ (dB)")
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=5.6, handletextpad=0.3, columnspacing=0.6)
    ax.set_ylim(min(ys) - 1.2, max(ys) + (1.6 if tg == 1e-3 else 2.2))
    save(fig, f"f04{nm_}")


# ---------------- Fig. 5(a): required Eb/N0 vs target SER, SF7: engine (solid) for K<=4, union bound (dashed) for the 32-pattern sets
tgs=[1e-2,1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9]
fig, ax = plt.subplots(figsize=W2)
for nm in ["LoRa", "ICS", "PS-ICS", "SSK-PS-ICS"]:
    y=json.load(open(W+f"f5a_{nm}.json"))["eng"]
    ax.plot(tgs, y, "-", marker=MK[nm], ms=3, color=COL[nm], label=LBL.get(nm,nm))
for nm in ["EICS", "LC-32", "PGL-32"]:
    y=json.load(open(W+f"f5a_uni_{nm}.json"))["uni"]
    ax.plot(tgs, y, "--", marker=MK[nm], ms=3, color=COL[nm], label=LBL.get(nm,nm)+" (union)")
ax.set_xscale("log"); ax.invert_xaxis(); ax.set(xlabel="target SER", ylabel=r"required $E_b/N_0$ (dB)")
ax.legend(frameon=False, fontsize=5.6, ncol=1, loc="upper left")
save(fig, "f05a")
