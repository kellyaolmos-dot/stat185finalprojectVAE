# STAT 185 Final Project: VAE Music Recommender

This project studies variational autoencoders (VAEs) as a way to learn low-dimensional embeddings of Spotify track audio features and use those embeddings for nearest-neighbor music recommendations. It compares VAEs to a plain autoencoder and PCA on reconstruction quality, genre-neighborhood match, and related diagnostics.

## What the code does

`vae_spotify.py` loads the Spotify Tracks dataset, standardizes audio features (plus log duration), and splits tracks into train / validation / test. It then:

1. Trains PCA, autoencoder, and VAE models across latent sizes \(k \in \{2, 3, 4, 6, 8\}\)
2. Evaluates test reconstruction MSE and genre match@10 in embedding space
3. Sweeps the VAE KL weight \(\beta\) and reports active latent units
4. Generates recommendation examples, seed-stability checks, and several figures
5. Writes all numeric results to `results.json`

## How to run

**Requirements:** `numpy`, `pandas`, `scikit-learn`, `torch`, `matplotlib`

Use the conda `python` interpreter that has those packages installed (not a bare Homebrew `python3`).

```bash
# Full run (about 80 epochs per model; slower)
python vae_spotify.py --data dataset.csv --out outputs/

# Fast smoke test (3 epochs)
python vae_spotify.py --data dataset.csv --out outputs/ --quick
```

## Files and figures

| Path | Description |
|------|-------------|
| `vae_spotify.py` | Main training, evaluation, and plotting script |
| `dataset.csv` | Spotify Tracks dataset used as input |
| `outputs/results.json` | All reported numbers from a run |
| `outputs/figures/` | Saved plots from a run |

Figures written to `outputs/figures/`:

- `fig1_embeddings_2d.png` — 2D PCA / AE / VAE embeddings by genre
- `fig2_mse_and_genre_match_vs_k.png` — reconstruction MSE and genre match vs \(k\)
- `fig3_latent_traversal.png` — decoded feature curves while walking a latent axis
- `fig4_beta_tradeoff.png` — reconstruction, KL, and genre match vs \(\beta\)
- `fig5_kl_per_dimension.png` — per-dimension KL for selected \(\beta\) values
- `fig6_generated_vs_real.png` — real vs VAE-generated feature histograms
- `figA_training_curve.png` — training / validation loss curve

## AI acknowledgement

Claude was used to help write and debug the code in this project.
