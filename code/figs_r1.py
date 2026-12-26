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
                    label=nm if SF == 7 else None, lw=0)
    ax.set_xscale("log"); ax.set(xlabel="spectral efficiency (b/s/Hz)", ylabel=r"$E_b/N_0$ (dB)")
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=5.6, handletextpad=0.3, columnspacing=0.6)
    ax.set_ylim(min(ys) - 1.2, max(ys) + (1.6 if tg == 1e-3 else 2.2))
    save(fig, f"f04{nm_}")

# ---------------- Fig. 5: required Eb/N0 versus the target SER at SF7 (engine; union bound dashed for the 32-pattern sets)
from engine_awgn import Scheme, union_ser, ebn0_for_fn
from schemes import SCHEMES
fig, ax = plt.subplots(figsize=W2)
tg = np.logspace(-2, -9, 15)
for nm in ["LoRa", "ICS", "PS-ICS", "SSK-PS-ICS", "EICS", "LC-32", "PGL-32"]:
    p, d = SCHEMES[nm]; Sc = Scheme(7, p, d)
    y = [Sc.ebn0_for(t, -2, 20) for t in tg]
    ax.plot(tg, y, "-", marker=MK[nm], ms=3, markevery=2, color=COL[nm], label=nm)
    if nm in ("EICS", "PGL-32"):
        yu = [ebn0_for_fn(union_ser, Sc, t) for t in tg]
        ax.plot(tg, yu, "--", color=COL[nm], lw=0.8)
ax.set_xscale("log"); ax.invert_xaxis(); ax.set(xlabel="target SER", ylabel=r"required $E_b/N_0$ (dB)")
ax.legend(frameon=False, fontsize=5.8, ncol=2, loc="upper left")
save(fig, "f05a")

# ---------------- Fig. 5(b): per-bit asymptotic penalty 10log10[SF/(beta(1-rho))] versus SF
fig, ax = plt.subplots(figsize=W2)
RHO = {"ICS": 0.5, "PS-ICS": 0.25, "SSK-PS-ICS": 0.25, "EICS": 0.75, "LC-32": 0.375, "PGL-32": 0.25}
sfs = np.arange(7, 13)
for nm, r in RHO.items():
    y = [10 * math.log10(sf / ((sf + math.log2(KS[nm])) * (1 - r))) for sf in sfs]
    ax.plot(sfs, y, "-", marker=MK[nm], ms=3.5, color=COL[nm], label=nm)
ax.axhline(0, color="k", lw=0.7)
ax.set(xlabel="spreading factor", ylabel="asymptotic penalty per bit (dB)")
ax.legend(frameon=False, fontsize=5.8, ncol=2)
save(fig, "f05b")

# ---------------- Fig. 6(a): CFO tolerance at SF7 (Monte Carlo, SER 1e-3)
fig, ax = plt.subplots(figsize=W2)
eps = [0.0, -0.1, -0.2, -0.3, -0.35, -0.4, -0.45]
for nm in ["LoRa", "ICS", "PS-ICS", "SSK-PS-ICS", "EICS", "LC-32", "PGL-32"]:
    y = []
    for e in eps:
        k1 = f"E1|SF7|{nm}|eps={e:.2f}|kap=0.0000"; k2 = f"E1b|SF7|{nm}|eps={e:.2f}|kap=0.0000"
        v = (G1.get(k1) or G2.get(k2) or {}).get("req_ebn0_db")
        y.append(v if v is not None else np.nan)
    ax.plot([-e for e in eps], y, "-", marker=MK[nm], ms=3.5, color=COL[nm], label=nm)
ax.set(xlabel=r"residual CFO $|\varepsilon|$ (bin)", ylabel=r"required $E_b/N_0$ (dB)"); ax.set_ylim(3.5, 20)
ax.legend(frameon=False, fontsize=5.8, ncol=2, loc="upper left")
save(fig, "f06a")

# ---------------- Fig. 6(b): SF12, required Eb/N0 versus Doppler-rate pre-compensation error (preamble CFO estimation, no tracking)
fig, ax = plt.subplots(figsize=W2)
errs = [1, 2, 3, 5]
for nm in ["LoRa", "PS-ICS", "SSK-PS-ICS", "LC-32", "PGL-32", "SSK-PGL-16"]:
    y = [G3[f"E2|SF12|{nm}|eph{e}"]["req_ebn0_db"] for e in errs]
    y = [v if v is not None else np.nan for v in y]
    ax.plot(errs, y, "-", marker=MK[nm], ms=3.5, color=COL[nm], label=nm)
ax.set(xlabel="Doppler-rate pre-compensation error (%)", ylabel=r"required $E_b/N_0$ (dB)"); ax.set_xticks(errs); ax.set_ylim(2.5, 16)
ax.legend(frameon=False, fontsize=5.8, ncol=2, loc="upper left")
save(fig, "f06b")

# ---------------- Fig. 7(a): ACLR/OBW versus block count and SF; 7(b) spectrum budget versus achievable rho
fig, ax = plt.subplots(figsize=W2)
for nm, lab, c, m in (("B4-PGL6", "$B=4$, $K=6$", "#eb6834", "v"), ("B8-PGL32", "$B=8$, $K=32$ (PGL-32)", "#1baf7a", "*"),
                      ("B16-mu2", "$B=16$, $K=7$", "#8a5cd6", "s")):
    sf = [s for s in (7, 8, 9, 10, 12) if f"SPEC|{nm}|SF{s}" in A]
    ax.plot(sf, [A[f"SPEC|{nm}|SF{s}"]["aclr_db"] for s in sf], "-", marker=m, ms=4, color=c, label=lab)
SPT = json.load(open(W + "spec_table.json"))
ax.plot([7, 9, 10, 12], [SPT[f"SF{s}|LoRa"]["aclr_db"] for s in (7, 9, 10, 12)], "-o", ms=3.5, color="k", label="LoRa")
ax.set(xlabel="spreading factor", ylabel="ACLR at 200 kHz spacing (dB)"); ax.legend(frameon=False, fontsize=5.8)
save(fig, "f07a")
fig, ax = plt.subplots(figsize=W2)
pts = [("B4-ICS2", "ICS ($B=4$)"), ("B4-PGL6", "PGL ($B=4$, $K=6$)"), ("B8-PS2", "PS-ICS ($B=8$)"), ("B8-PGL8", "PGL-8 ($B=8$)"),
       ("B16-PS2", "PS ($B=16$)"), ("B16-mu2", r"$\mu\leq 2$ ($B=16$, $K=7$)")]
for SF, mk in ((7, "o"), (10, "s")):
    xs, ys = [], []
    for nm, lab in pts:
        r = A.get(f"SPEC|{nm}|SF{SF}");
        if not r or "rho_allbin" not in r: continue
        xs.append(r["rho_allbin"]); ys.append(r["aclr_db"])
        ax.annotate(lab, (r["rho_allbin"], r["aclr_db"]), textcoords="offset points", xytext=(4, -2), fontsize=5.0)
    ax.plot(xs, ys, mk, color="#2a78d6" if SF == 7 else "#eb6834", ms=4.5, label=f"SF{SF}")
ax.axhline(SPT["SF7|LoRa"]["aclr_db"], color="#2a78d6", ls=":", lw=0.8); ax.axhline(SPT["SF10|LoRa"]["aclr_db"], color="#eb6834", ls=":", lw=0.8)
ax.set(xlabel=r"$\rho_{\max}$ over all bins", ylabel="ACLR (dB)"); ax.set_xlim(0.08, 0.62); ax.legend(frameon=False, fontsize=6, loc="lower right")
save(fig, "f07b")

# ---------------- Fig. 8: pass level
P3 = json.load(open(W + "phase3.json")); P3b = json.load(open(W + "phase3b.json"))
# (a) best SF: delivered payload per pass versus SF, 51 B, overhead pass, eta 0.05, uncoded and coded, rule99
fig, ax = plt.subplots(figsize=W2)
for nm in ["LoRa", "SSK-PS-ICS", "PGL-32"]:
    for c, ls in (("u", "--"), ("c", "-")):
        y = [P3b[f"DEC|SF{s}|{nm}|D51|eta0.05|th90|{c}"]["r99_every"][0] / 1e3 for s in range(7, 13)]
        ax.plot(range(7, 13), y, ls, marker=MK[nm], ms=3.5, color=COL[nm], label=f"{nm}, {'coded' if c == 'c' else 'uncoded'}")
ax.set(xlabel="spreading factor", ylabel="delivered payload (kbit/pass)"); ax.legend(frameon=False, fontsize=5.5, ncol=1)
save(fig, "f08a")
# (b) eta sweep: gain over LoRa (%), SF10, 20 B and 51 B, uncoded rule99
fig, ax = plt.subplots(figsize=W2)
etas = [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
for nm in ["SSK-PS-ICS", "EICS", "PGL-32"]:
    for grp, ls in (("eta", "--"), ("eta51", "-")):
        g = [100 * (P3[f"SENS|{grp}|{nm}|{e}"]["r99_every"][0] / P3[f"SENS|{grp}|LoRa|{e}"]["r99_every"][0] - 1) for e in etas]
        ax.plot(range(len(etas)), g, ls, marker=MK[nm], ms=3.5, color=COL[nm], label=f"{nm}, {'51' if grp == 'eta51' else '20'} B")
ax.set_xticks(range(len(etas))); ax.set_xticklabels([str(e) for e in etas])
ax.axhline(0, color="k", lw=0.7); ax.set(xlabel=r"residual Doppler-rate fraction $\eta$", ylabel="gain over LoRa (%)")
ax.legend(frameon=False, fontsize=5.5, ncol=1, loc="upper left")
save(fig, "f08b")
# (c) altitude and (d) maximum elevation: gain over LoRa (%), SF10, 20 B
for grp, vals, xl, nm_ in (("alt", [400, 550, 800, 1200], "orbit altitude (km)", "c"), ("elev", [20, 30, 45, 60, 90], r"maximum elevation $\theta_{\max}$ (deg)", "d")):
    fig, ax = plt.subplots(figsize=W2)
    for nm in ["SSK-PS-ICS", "EICS", "PGL-32"]:
        g = [100 * (P3[f"SENS|{grp}|{nm}|{v}"]["r99_every"][0] / P3[f"SENS|{grp}|LoRa|{v}"]["r99_every"][0] - 1) for v in vals]
        ax.plot(vals, g, "-", marker=MK[nm], ms=3.5, color=COL[nm], label=nm)
    ax.axhline(0, color="k", lw=0.7); ax.set(xlabel=xl, ylabel="gain over LoRa (%)"); ax.legend(frameon=False, fontsize=5.8)
    save(fig, f"f08{nm_}")
