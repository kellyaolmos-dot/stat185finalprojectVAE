"""
STAT 185 final project: VAE music recommender on the Spotify Tracks Dataset.

Usage:
    python vae_spotify.py --data dataset.csv --out outputs/
    python vae_spotify.py --data dataset.csv --out outputs/ --quick   # fast smoke test

Produces figures in <out>/figures and all numbers in <out>/results.json.
Requires: numpy, pandas, scikit-learn, torch, matplotlib.
"""

import argparse, json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AUDIO = ["danceability", "energy", "loudness", "speechiness", "acousticness",
         "instrumentalness", "liveness", "valence", "tempo"]
FEATS = AUDIO + ["log_duration"]
SEED = 185
PLOT_GENRES = ["classical", "death-metal", "hip-hop", "sleep", "salsa"]

torch.set_num_threads(max(1, os.cpu_count() or 1))


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_data(path):
    d = pd.read_csv(path)
    d = d.drop(columns=[c for c in d.columns if c.startswith("Unnamed")])
    n_raw = len(d)
    d = d.dropna()
    d = d.drop_duplicates("track_id", keep="first").reset_index(drop=True)
    d["log_duration"] = np.log(d["duration_ms"])
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(d))
    n_te, n_va = int(0.2 * len(d)), int(0.1 * len(d))
    split = np.empty(len(d), dtype=object)
    split[perm[:n_te]] = "test"
    split[perm[n_te:n_te + n_va]] = "val"
    split[perm[n_te + n_va:]] = "train"
    d["split"] = split
    tr = d[d.split == "train"]
    mean, sd = tr[FEATS].mean().values, tr[FEATS].std().values
    X = ((d[FEATS].values - mean) / sd).astype(np.float32)
    info = dict(n_raw=n_raw, n_unique=len(d), n_genres=int(d.track_genre.nunique()),
                n_train=int((split == "train").sum()), n_val=int((split == "val").sum()),
                n_test=int((split == "test").sum()))
    return d, X, mean, sd, info


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def mlp(sizes):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return layers


class VAE(nn.Module):
    """Encoder d -> 64 -> 32 -> (mu, log sigma^2) in R^k; decoder k -> 32 -> 64 -> d.
    learn_s2=True learns the decoder noise variance s^2 (a 'calibrated decoder')."""
    def __init__(self, d, k, hidden=(64, 32), learn_s2=False):
        super().__init__()
        self.log_s2 = nn.Parameter(torch.zeros(1)) if learn_s2 else None
        self.enc = nn.Sequential(*mlp([d, *hidden]))
        self.mu = nn.Linear(hidden[-1], k)
        self.logvar = nn.Linear(hidden[-1], k)
        self.dec = nn.Sequential(*mlp([k, *hidden[::-1]]), nn.Linear(hidden[0], d))

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.logvar(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)   # reparameterization
        return self.dec(z), mu, logvar


class AE(nn.Module):
    """Plain autoencoder with the same architecture (no noise, no KL)."""
    def __init__(self, d, k, hidden=(64, 32)):
        super().__init__()
        self.enc = nn.Sequential(*mlp([d, *hidden]), nn.Linear(hidden[-1], k))
        self.dec = nn.Sequential(*mlp([k, *hidden[::-1]]), nn.Linear(hidden[0], d))

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z, None


def losses(model, x, beta, s2):
    xhat, mu, logvar = model(x)
    sq = ((x - xhat) ** 2).sum(1)
    if getattr(model, "log_s2", None) is not None:           # learned s^2: full Gaussian -log p(x|z)
        recon = 0.5 * torch.exp(-model.log_s2) * sq + 0.5 * x.shape[1] * model.log_s2
    else:                                                    # fixed s^2: -log p(x|z) up to a constant
        recon = 0.5 / s2 * sq
    if logvar is None:
        kl = torch.zeros_like(recon)
    else:
        kl = 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).sum(1)  # KL(q(z|x) || N(0, I))
    return (recon + beta * kl).mean(), recon.mean(), kl.mean()


def train(kind, k, X_tr, X_va, beta=1.0, seed=SEED, s2=1.0, epochs=80, warmup=10,
          patience=8, batch=256, lr=1e-3, learn_s2=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    d = X_tr.shape[1]
    model = VAE(d, k, learn_s2=learn_s2) if kind == "vae" else AE(d, k)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    xt, xv = torch.from_numpy(X_tr), torch.from_numpy(X_va)
    g = torch.Generator().manual_seed(seed)
    warm = warmup if kind == "vae" else 1
    best, bad, best_state, hist = np.inf, 0, None, []
    for ep in range(epochs):
        b_now = beta * min(1.0, (ep + 1) / warm) if kind == "vae" else 0.0   # KL annealing
        model.train()
        perm = torch.randperm(len(xt), generator=g)
        tot = 0.0
        for i in range(0, len(xt), batch):
            xb = xt[perm[i:i + batch]]
            loss, _, _ = losses(model, xb, b_now, s2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            torch.manual_seed(seed + 10_000)
            vl, vr, vk = losses(model, xv, beta if kind == "vae" else 0.0, s2)
        hist.append(dict(epoch=ep + 1, train=tot / len(xt), val=vl.item(),
                         val_recon=vr.item(), val_kl=vk.item()))
        if ep + 1 >= warm:
            if vl.item() < best - 1e-4:
                best, bad = vl.item(), 0
                best_state = {n: p.clone() for n, p in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, hist


# ----------------------------------------------------------------------------
# Evaluation helpers
# ----------------------------------------------------------------------------
@torch.no_grad()
def embed(model, X):
    x = torch.from_numpy(X)
    if isinstance(model, VAE):
        return model.encode(x)[0].numpy()       # posterior mean mu(x)
    return model.enc(x).numpy()


@torch.no_grad()
def recon_mse(model, X):
    x = torch.from_numpy(X)
    z = torch.from_numpy(embed(model, X))
    return float(((x - model.dec(z)) ** 2).mean())


@torch.no_grad()
def kl_per_dim(model, X):
    mu, lv = model.encode(torch.from_numpy(X))
    return (0.5 * (mu ** 2 + lv.exp() - lv - 1)).mean(0).numpy()


def active_units(model, X, thresh=0.01):
    """Burda et al. (2016): dimension j is active if Var_x(mu_j(x)) > 0.01."""
    return int((embed(model, X).var(0) > thresh).sum())


def neighbors(E, queries, K=10):
    nn_ = NearestNeighbors(n_neighbors=K + 1).fit(E)
    idx = nn_.kneighbors(E[queries], return_distance=False)
    out = []
    for q, row in zip(queries, idx):
        row = [j for j in row if j != q][:K]
        out.append(row)
    return np.array(out)


def genre_match(E, genres, queries, K=10):
    nb = neighbors(E, queries, K)
    return float((genres[nb] == genres[queries][:, None]).mean())


def jaccard(A, B):
    return float(np.mean([len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(A, B)]))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    figdir = os.path.join(a.out, "figures")
    os.makedirs(figdir, exist_ok=True)
    EP = 3 if a.quick else 80
    t0 = time.time()

    d, X, mean, sd, info = load_data(a.data)
    tr, va, te = (d.split == s for s in ("train", "val", "test"))
    Xtr, Xva, Xte = X[tr.values], X[va.values], X[te.values]
    g_te = d.loc[te, "track_genre"].to_numpy(dtype=str)
    rng = np.random.default_rng(SEED)
    queries = rng.choice(len(Xte), 3000, replace=False)
    chance = float(np.mean([(g_te == g_te[q]).mean() for q in queries]))
    R = dict(data=info, chance_genre_match=chance)
    R["raw_genre_match@10"] = genre_match(Xte, g_te, queries)
    print(info, f"chance={chance:.4f}", f"raw={R['raw_genre_match@10']:.3f}", flush=True)

    # ---------------- Example 1: PCA vs AE vs VAE across k ----------------
    ks = [2, 3, 4, 6, 8]
    sweep, models = {}, {}
    for k in ks:
        p = PCA(k, random_state=SEED).fit(Xtr)
        pca_mse = float(((Xte - p.inverse_transform(p.transform(Xte))) ** 2).mean())
        ae, _ = train("ae", k, Xtr, Xva, epochs=EP)
        vae, _ = train("vae", k, Xtr, Xva, beta=1.0, epochs=EP)                    # fixed s^2 = 1
        cal, hist = train("vae", k, Xtr, Xva, beta=1.0, epochs=EP, learn_s2=True)  # learned s^2
        models[k] = dict(pca=p, ae=ae, vae=vae, cal=cal, hist=hist)
        sweep[k] = dict(
            pca_mse=pca_mse, ae_mse=recon_mse(ae, Xte), vae_mse=recon_mse(vae, Xte),
            cal_mse=recon_mse(cal, Xte),
            pca_gm=genre_match(p.transform(Xte), g_te, queries),
            ae_gm=genre_match(embed(ae, Xte), g_te, queries),
            vae_gm=genre_match(embed(vae, Xte), g_te, queries),
            cal_gm=genre_match(embed(cal, Xte), g_te, queries),
            vae_active=active_units(vae, Xte), cal_active=active_units(cal, Xte),
            cal_s2=float(cal.log_s2.exp().detach()), cal_epochs=len(hist))
        print("k", k, {m: round(v, 4) for m, v in sweep[k].items()}, f"{time.time()-t0:.0f}s", flush=True)
    R["k_sweep"] = sweep

    # Fig 1: 2-D embeddings
    k2 = models[2]
    mask = np.isin(g_te, PLOT_GENRES)
    sub = []
    for gname in PLOT_GENRES:
        ids = np.where(g_te == gname)[0]
        sub += list(rng.choice(ids, min(300, len(ids)), replace=False))
    sub = np.array(sub)
    embs = [("PCA", k2["pca"].transform(Xte[sub])), ("Autoencoder", embed(k2["ae"], Xte[sub])),
            ("VAE ($\\beta=1$, learned $s^2$)", embed(k2["cal"], Xte[sub]))]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    colors = plt.cm.tab10(np.arange(len(PLOT_GENRES)))
    for ax, (name, E) in zip(axs, embs):
        for c, gname in zip(colors, PLOT_GENRES):
            m = g_te[sub] == gname
            ax.scatter(E[m, 0], E[m, 1], s=6, alpha=0.6, color=c, label=gname)
        lab = "PC" if name == "PCA" else "latent dimension"
        ax.set_xlabel(f"{lab} 1"); ax.set_ylabel(f"{lab} 2"); ax.set_title(name)
    axs[-1].legend(markerscale=3, title="Genre (not used in training)", fontsize=8, loc="best")
    fig.tight_layout(); fig.savefig(f"{figdir}/fig1_embeddings_2d.png", dpi=200); plt.close(fig)

    # Fig 2: reconstruction error and genre match vs k
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for key, lab, mk in [("pca", "PCA", "o"), ("ae", "Autoencoder", "s"),
                         ("vae", "VAE, fixed $s^2=1$", "v"), ("cal", "VAE, learned $s^2$", "^")]:
        axs[0].plot(ks, [sweep[k][f"{key}_mse"] for k in ks], marker=mk, label=lab)
        axs[1].plot(ks, [sweep[k][f"{key}_gm"] for k in ks], marker=mk, label=lab)
    axs[1].axhline(R["raw_genre_match@10"], ls="--", c="gray", label="All 10 raw features")
    axs[1].axhline(chance, ls=":", c="black", label="Chance")
    axs[0].set_xlabel("Latent dimension $k$"); axs[0].set_ylabel("Test reconstruction MSE (standardized units)")
    axs[1].set_xlabel("Latent dimension $k$"); axs[1].set_ylabel("Genre match@10 (test tracks)")
    axs[0].legend(); axs[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{figdir}/fig2_mse_and_genre_match_vs_k.png", dpi=200); plt.close(fig)

    # Fig 3: latent traversal (k = 2 VAE)
    grid = np.linspace(-3, 3, 61).astype(np.float32)
    show = ["energy", "acousticness", "danceability", "valence", "instrumentalness"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for j, ax in enumerate(axs):
        z = np.zeros((len(grid), 2), np.float32); z[:, j] = grid
        with torch.no_grad():
            xs = k2["cal"].dec(torch.from_numpy(z)).numpy() * sd + mean
        for f in show:
            ax.plot(grid, xs[:, FEATS.index(f)], label=f)
        ax.set_xlabel(f"Latent dimension {j+1} (other dimension fixed at 0)")
    axs[0].set_ylabel("Decoded feature value (original scale, 0 to 1)")
    axs[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{figdir}/fig3_latent_traversal.png", dpi=200); plt.close(fig)

    # Recommendation table (k = 8, VAE vs PCA, searching all tracks)
    K_REC = 8
    Xall = X
    E_v = embed(models[K_REC]["cal"], Xall); E_p = models[K_REC]["pca"].transform(Xall)
    table = {}
    for gname in ["classical", "hip-hop"]:
        cand = d[(d.track_genre == gname)].sort_values("popularity", ascending=False)
        q = int(cand.index[0])
        row = {"seed": f"{d.track_name[q]} - {d.artists[q]} ({gname})"}
        for name, E in [("VAE", E_v), ("PCA", E_p)]:
            nb = neighbors(E, np.array([q]), 5)[0]
            row[name] = [f"{d.track_name[j]} - {d.artists[j]} ({d.track_genre[j]})" for j in nb]
        table[gname] = row
    R["recommendations_k8"] = table

    # ---------------- Example 2: what breaks ----------------
    KB = 8
    betas = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    bsweep, bmodels = {}, {}
    for b in betas:
        m = models[KB]["vae"] if b == 1.0 else train("vae", KB, Xtr, Xva, beta=b, epochs=EP)[0]
        bmodels[b] = m
        kpd = kl_per_dim(m, Xte)
        bsweep[b] = dict(mse=recon_mse(m, Xte), kl=float(kpd.sum()), active=active_units(m, Xte),
                         gm=genre_match(embed(m, Xte), g_te, queries), kl_per_dim=kpd.tolist())
        print("beta", b, {x: (round(y, 4) if not isinstance(y, list) else None) for x, y in bsweep[b].items()},
              f"{time.time()-t0:.0f}s", flush=True)
    R["beta_sweep_k8"] = bsweep

    # Fig 4: beta trade-off
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    axs[0].plot(betas, [bsweep[b]["mse"] for b in betas], marker="o")
    axs[0].set_ylabel("Test reconstruction MSE (standardized units)")
    axs[1].plot(betas, [bsweep[b]["kl"] for b in betas], marker="o", color="C1")
    for b in betas:
        axs[1].annotate(f"{bsweep[b]['active']}/8 active", (b, bsweep[b]["kl"]), fontsize=7,
                        textcoords="offset points", xytext=(4, 4))
    axs[1].set_ylabel("Average KL to prior (nats per track)")
    axs[2].plot(betas, [bsweep[b]["gm"] for b in betas], marker="o", color="C2")
    axs[0].axhline(sweep[KB]["cal_mse"], ls=":", c="C3", label="VAE, learned $s^2$, $\\beta=1$")
    axs[0].axhline(sweep[KB]["pca_mse"], ls="--", c="gray", label="PCA, $k=8$")
    axs[0].legend(fontsize=8)
    axs[2].axhline(sweep[KB]["pca_gm"], ls="--", c="gray", label="PCA, $k=8$")
    axs[2].axhline(sweep[KB]["cal_gm"], ls=":", c="C3", label="VAE, learned $s^2$, $\\beta=1$")
    axs[2].set_ylabel("Genre match@10 (test tracks)"); axs[2].legend(fontsize=8)
    for ax in axs:
        ax.set_xscale("log"); ax.set_xlabel("$\\beta$ (log scale), $k=8$")
    fig.tight_layout(); fig.savefig(f"{figdir}/fig4_beta_tradeoff.png", dpi=200); plt.close(fig)

    # Fig 5: per-dimension KL
    show_b = [0.25, 1.0, 4.0]
    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.27
    for i, b in enumerate(show_b):
        v = np.sort(bsweep[b]["kl_per_dim"])[::-1]
        ax.bar(np.arange(1, KB + 1) + (i - 1) * w, v, width=w, label=f"$\\beta={b}$")
    ax.set_xlabel("Latent dimension (sorted by KL, largest first)")
    ax.set_ylabel("Average KL per dimension (nats)")
    ax.legend()
    fig.tight_layout(); fig.savefig(f"{figdir}/fig5_kl_per_dimension.png", dpi=200); plt.close(fig)

    # Fig 6: generated vs real feature distributions
    gen_model = models[KB]["cal"]
    torch.manual_seed(SEED)
    with torch.no_grad():
        Xg = gen_model.dec(torch.randn(20000, KB)).numpy() * sd + mean
    Xreal = d.loc[te, FEATS].values
    feats6 = ["instrumentalness", "speechiness", "acousticness", "energy"]
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.6))
    for ax, f in zip(axs, feats6):
        j = FEATS.index(f)
        lo, hi = min(Xreal[:, j].min(), Xg[:, j].min()), max(Xreal[:, j].max(), Xg[:, j].max())
        bins = np.linspace(lo, hi, 50)
        ax.hist(Xreal[:, j], bins=bins, density=True, alpha=0.55, label="Real (test tracks)")
        ax.hist(Xg[:, j], bins=bins, density=True, alpha=0.55, label="Generated by VAE")
        ax.set_xlabel(f"{f} (original scale)"); ax.set_ylabel("Density")
    axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{figdir}/fig6_generated_vs_real.png", dpi=200); plt.close(fig)
    R["generated_share_instrumentalness_below_0.01"] = float((Xg[:, FEATS.index("instrumentalness")] < 0.01).mean())
    R["real_share_instrumentalness_below_0.01"] = float((Xreal[:, FEATS.index("instrumentalness")] < 0.01).mean())

    # Seed stability of recommendations
    seeds = [SEED, 1, 2, 3, 4]
    q_small = queries[:1000]
    lists = {"vae": [], "ae": []}
    for s in seeds:
        for kind in ("vae", "ae"):
            if s == SEED:
                m = models[KB]["cal" if kind == "vae" else "ae"]
            else:
                m = train(kind, KB, Xtr, Xva, seed=s, epochs=EP, learn_s2=(kind == "vae"))[0]
            lists[kind].append(neighbors(embed(m, Xte), q_small, 10))
    stab = {kind: float(np.mean([jaccard(L[i], L[j]) for i in range(5) for j in range(i + 1, 5)]))
            for kind, L in lists.items()}
    stab["pca"] = 1.0
    R["seed_stability_jaccard@10_k8"] = stab
    print("stability", stab, flush=True)

    # Appendix figure: training curves
    h = models[KB]["hist"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([e["epoch"] for e in h], [e["train"] for e in h], label="Train loss (annealed $\\beta$)")
    ax.plot([e["epoch"] for e in h], [e["val"] for e in h], label="Validation loss ($\\beta=1$)")
    ax.set_title("VAE with learned $s^2$, $k=8$")
    ax.axvline(10, ls=":", c="gray", label="End of KL warm-up")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Negative ELBO per track"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{figdir}/figA_training_curve.png", dpi=200); plt.close(fig)

    R["runtime_sec"] = time.time() - t0
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(R, f, indent=2)
    print(f"done in {R['runtime_sec']:.0f}s", flush=True)


if __name__ == "__main__":
    main()