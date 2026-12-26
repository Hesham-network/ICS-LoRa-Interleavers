"""PGL(2,q) interleaver sets (q prime, B=q+1) and the set-level converse.

Translation classes: p ~ p+d (mod B). c_d(p,q) counts b with p(b)-q(b) = d.
Converse: the B*K translates of a set with max multiplicity mu pairwise agree in <= mu
positions, so B*K <= B!/(B-mu-1)!, i.e. K <= (B-1)!/(B-mu-1)!.
"""
import itertools, math, numpy as np

def pgl_set(q):
    INF = q
    def act(a, b, c, d, z):
        if z == INF:
            return INF if c == 0 else (a * pow(c, -1, q)) % q
        num = (a * z + b) % q; den = (c * z + d) % q
        return INF if den == 0 else (num * pow(den, -1, q)) % q
    mats = [(a, b, c, d) for a, b, c, d in itertools.product(range(q), repeat=4) if (a * d - b * c) % q]
    perms = {tuple(act(*M, z) for z in range(q + 1)) for M in mats}
    # find a single (q+1)-cycle (Singer cycle) and relabel its orbit as 0..q
    for g in perms:
        orb = [INF]
        while len(orb) <= q:
            nxt = g[orb[-1]]
            if nxt == INF: break
            orb.append(nxt)
        if len(orb) == q + 1 and g[orb[-1]] == INF:
            break
    lab = {z: i for i, z in enumerate(orb)}
    G = sorted({tuple(lab[g[z]] for z in orb) for g in perms})
    B = q + 1
    classes = {}
    for g in G:
        key = min(tuple((x + d) % B for x in g) for d in range(B))
        classes.setdefault(key, g)
    return len(perms), sorted(classes.keys())

def cd_matrix(P, Q):
    """c_d for all pairs: P (K1,B), Q (K2,B) -> (K1,K2,B)."""
    B = P.shape[1]
    D = (P[:, None, :] - Q[None, :, :]) % B
    return np.stack([(D == d).sum(-1) for d in range(B)], -1)

def max_mu(S):
    S = np.asarray(S); C = cd_matrix(S, S).max(-1)
    np.fill_diagonal(C, 0); return C.max()

def bound(B, mu):
    return math.factorial(B - 1) // math.factorial(B - mu - 1)

if __name__ == "__main__":
    for q in (3, 5, 7, 11, 13, 31):
        n, cls = pgl_set(q); B = q + 1
        print(f"B={B:2d} |PGL|={n:6d} classes={len(cls):4d} bound(mu=2)={bound(B,2):4d} max mu={max_mu(cls)}")
        np.save(f"work/pgl_B{B}.npy", np.array(cls))
    # brute force: largest mu<=2 class set for B=4 and B=6 (exhaustive clique)
    import networkx as nx
    for B in (4, 6):
        allc = sorted({min(tuple((x + d) % B for x in p) for d in range(B)) for p in itertools.permutations(range(B))})
        A = np.array(allc); M = cd_matrix(A, A).max(-1)
        G = nx.Graph(); G.add_nodes_from(range(len(A)))
        G.add_edges_from((i, j) for i in range(len(A)) for j in range(i + 1, len(A)) if M[i, j] <= 2)
        k = max(len(c) for c in nx.find_cliques(G))
        print(f"exhaustive B={B}: {len(A)} classes, K_max(mu<=2)={k}, bound={bound(B,2)}")
