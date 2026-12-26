"""Same-SF co-channel interference / coexistence with legacy LoRa (R2/R3: collisions and coexistence).

Desired symbol of scheme A (detected by A's receiver) plus one interfering packet of scheme B with power
ratio SIR (dB), random timing offset (uniform over a symbol, the window then contains the tails of two
consecutive interfering symbols), random carrier phase, a random residual frequency offset uniform in
[-0.5, 0.5] bin between the two transmitters, and AWGN at Eb/N0 = 20 dB (interference-limited).
Output: SER(SIR) and the capture threshold SIR at which a 20-byte packet survives with probability 0.9.
"""
import json, math, os, sys, time
import numpy as np, torch
os.environ.setdefault("ICSS_QUICK", "0")
src = open(os.path.join(os.path.dirname(__file__), "icss_r1_gpu_part4.py")).read()
src = src.split("# ----------------------------------------------------------------------------- T : SER tables")[0]
src = src.replace('OUT = "icss_r1_results_part4.json"', 'OUT = "work/_collide_dummy.json"').replace('LOG = "icss_r1_log_part4.txt"', 'LOG = "work/_collide.log"')
exec(src)
torch.set_num_threads(2)

def interf_ser(SFv, A, Bn, sir_db, nsym, seed=0, ebn0_db=20.0):
    cbA = Codebook(A, SFv); cbB = Codebook(Bn, SFv); N = cbA.N
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    gs = cbA.beta * 10**(ebn0_db / 10); sig = math.sqrt(N / gs)
    amp = 10**(-sir_db / 20)
    bs = max(64, min(4096, 2**22 // (N * 8))); err = 0; done = 0; n = cbA.n
    while done < nsym:
        k = torch.randint(0, N, (bs,), device=DEV, generator=g); i = torch.randint(0, cbA.K, (bs,), device=DEV, generator=g)
        x = cbA.tx(k, i)
        k2 = torch.randint(0, N, (2 * bs,), device=DEV, generator=g); i2 = torch.randint(0, cbB.K, (2 * bs,), device=DEV, generator=g)
        z = cbB.tx(k2, i2).view(bs, 2 * N)
        off = torch.randint(0, N, (bs,), device=DEV, generator=g)
        idx = off[:, None] + torch.arange(N, device=DEV)[None, :]
        zi = torch.gather(z, 1, idx)
        df = (torch.rand(bs, 1, device=DEV, generator=g, dtype=torch.float64) - 0.5)
        ph = 2 * math.pi * torch.rand(bs, 1, device=DEV, generator=g, dtype=torch.float64)
        rot = torch.exp(1j * (ph + 2 * math.pi * df * n[None, :] / N)).to(torch.complex64)
        y = x + amp * zi * rot + cnoise((bs, N), sig, g)
        kh, ih = cbA.detect(y)
        err += int(((kh != k) | (ih != i)).sum()); done += bs
    return err / done

PAIRS = [("LoRa", "LoRa"), ("LoRa", "SSK-PS-ICS"), ("LoRa", "PGL-32"),
         ("SSK-PS-ICS", "LoRa"), ("SSK-PS-ICS", "SSK-PS-ICS"), ("PGL-32", "LoRa"), ("PGL-32", "PGL-32")]
if __name__ == "__main__":
    out = {}; t0 = time.time()
    for SFv, nsym in ((7, 20000), (10, 6000)):
        for A, Bn in PAIRS:
            K = SCHEMES[A][0]; beta = SFv + math.log2(len(K)); L = math.ceil((8 * 20 + 16) / beta)
            sirs = np.arange(-12, 8.1, 1.0); ser = []
            for s in sirs:
                ser.append(interf_ser(SFv, A, Bn, float(s), nsym, seed=int(s * 10) + 1000))
            ser = np.array(ser); target = 1 - 0.9**(1 / L)
            lo = np.log(np.maximum(ser, 0.5 / nsym)); thr = None
            for j in range(len(sirs) - 1):
                if ser[j] >= target > ser[j + 1]:
                    thr = sirs[j] + (np.log(target) - lo[j]) / (lo[j + 1] - lo[j]); break
            out[f"SF{SFv}|{A}<-{Bn}"] = {"sir": sirs.tolist(), "ser": ser.tolist(), "L": L, "target_ser": target,
                                         "capture_thr_db": None if thr is None else float(thr)}
            print(SFv, A, "<-", Bn, "thr", None if thr is None else round(float(thr), 2), "%.0fs" % (time.time() - t0), flush=True)
            json.dump(out, open("work/collide.json", "w"), indent=1)
