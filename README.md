# Zeldovich-VAE-Pilot
2D Zel'dovich density maps + convolutional VAE, evaluated against a Gaussian baseline (toy pilot)

## Goal, and what this is not
A small pilot of the workflow in the project description: simulate structure formation, train a generative model on the output, judge it with statistics. It is a toy 2D pilot using the Zel'dovich approximation (first-order Lagrangian perturbation theory), not an N-body code, not 3D, and not research.

## How to reproduce
Run `pilot.ipynb` top to bottom. Base seed 1234; map i uses seed [1234, i]. Device used: NVIDIA GeForce RTX 4060 Laptop GPU.
Config: N=64, n_s=-1.0, k_cut=16.0, sigma_disp=1.5, M=10000, z_dim=64, beta=1.0, epochs=60, batch size=128, lr=0.001, KL warm-up=10 epochs. Training data: fresh maps every epoch (seeds [2234, epoch, i]); validation and test maps are fixed.

## Method
- Simulator: Gaussian random field with P(k) = k^n_s exp(-(k/k_cut)^2); Zel'dovich displacement psi(k) = i k delta(k)/k^2; cloud-in-cell deposit on a periodic grid.
- Preprocessing: y = log(1 + rho/rho_mean), standardised with training-set mean/std (0.6655, 0.2274). Split 80/10/10 by index.
- Model: convolutional VAE with circular padding (periodic boundaries), sum-squared-error + beta*KL, KL warm-up, best-validation checkpoint.

## Sanity checks
![sanity](figures/fig0_sanity_checks.png)  ![scan](figures/fig0b_sigma_disp_scan.png)
- Mass conservation: max |mean(delta)| = 1.6e-16.
- Linear-theory limit (sigma_disp = 0.05): corr(delta, delta_lin) = 0.891 on average. Not exactly 1 because CIC on a grid acts like a finite-difference derivative, which differs from the spectral derivative at high k.
- Spectrum slope of delta_lin at k=1..6: -0.91 (n_s = -1.0).
- I chose sigma_disp = 1.5, because there was a lot of noise at 0.5 and 1.0 with weak filaments while 2.0 and 3.0 show large grid aligned artefacts from the one particle per cell lattice. 1.5 sits in between. 

## Results
![maps](figures/fig1_map_grid.png)  ![pk](figures/fig2_power_spectrum.png)  ![pdf](figures/fig3_pixel_pdf.png)

| set | Pk_err_k<8 | Pk_err_k>=16 | Pk_ratio_k>=16 | skewness | W1_pixels |
|---|---|---|---|---|---|
| Noise floor (train vs test) | 0.0034 | 0.0059 | 0.9981 | 2.2469 | 0.0007 |
| Simulation (test), reference | 0.0000 | 0.0000 | 1.0000 | 2.2788 | 0.0000 |
| VAE samples (z=64, beta=1.0) | 0.4675 | 0.9984 | 0.0016 | 1.5724 | 0.1727 |
| VAE reconstructions (z=64, beta=1.0) | 0.4232 | 0.9979 | 0.0021 | 1.8285 | 0.1693 |
| Gaussian baseline | 0.0215 | 0.0078 | 0.9948 | -0.0016 | 0.1316 |
| VAE samples (z=64, beta=0.1) | 0.5444 | 0.9984 | 0.0016 | 1.4468 | 0.1852 |
| VAE reconstructions (z=64, beta=0.1) | 0.3958 | 0.9964 | 0.0036 | 2.0063 | 0.1656 |
| VAE samples (z=256, beta=1.0) | 0.2922 | 0.9418 | 0.0582 | 1.6089 | 0.1097 |
| VAE reconstructions (z=256, beta=1.0) | 0.1483 | 0.9386 | 0.0614 | 2.0110 | 0.1026 |
| VAE samples (z=1024, beta=1.0) | 0.3043 | 0.8902 | 0.1098 | 1.4587 | 0.0917 |
| VAE reconstructions (z=1024, beta=1.0) | 0.0779 | 0.8394 | 0.1606 | 2.1880 | 0.0728 |
| VAE samples, fitted-Gaussian prior (z=64, beta=1.0) | 0.4299 | 0.9988 | 0.0012 | 1.4907 | 0.1680 |
| VAE samples, fitted-Gaussian prior (z=256, beta=1.0) | 0.1639 | 0.9601 | 0.0399 | 1.5297 | 0.1030 |

![latent ablation](figures/fig6_latent_size_ablation.png)

| model | active_dims | epochs | best_epoch | final_val_KL | k_cliff_measured | k_cliff_predicted_sqrt(z/pi) | P/Pref_at_k=1 |
|---|---|---|---|---|---|---|---|
| z=64, beta=1.0 | 64/64 | 60 | 54 | 121.701 | 5 | 4.5 | 0.646 |
| z=64, beta=0.1 | 64/64 | 60 | 53 | 200.716 | 5 | 4.5 | 0.497 |
| z=256, beta=1.0 | 256/256 | 60 | 55 | 368.268 | 11 | 9.0 | 0.459 |
| z=1024, beta=1.0 | 1024/1024 | 120 | 118 | 594.691 | 14 | 18.1 | 0.495 |


All numbers come from one run (seed 1234, RTX 4060 Laptop GPU). Wording below is "consistent with", not "confirmed".

### 1. First attempt: overfitting, diagnosed and fixed
With a fixed 8,000-map training set the validation loss bottomed out at epoch 4 of 60 while training loss kept falling (see `figures_baseline/`, tag `v1-baseline`). Generating fresh maps every epoch fixed this: best validation epochs were 54 (z=64), 53 (z=64, β=0.1) and 55 (z=256) of 60, and 118 of 120 for z=1024.

### 2. What the VAE gets right and wrong
- It reproduces some large-scale structure but loses almost all power at high k. At k ≥ 16 the generated spectrum keeps only 0.2% (z=64), 5.8% (z=256) and 11.0% (z=1024) of the true power, against 99.5% for the Gaussian baseline.
- Samples are skewed (1.57, 1.61, 1.46 for z=64, 256, 1024) but less than the simulation (2.28). The largest generated density is about 3.3, against about 16 in the simulation, so the dense tail is missing.
- Reconstructions are better than samples at every z (for z=1024, k<8 error 0.08 vs 0.30).

### 3. Latent size and the spectrum cutoff
The power-spectrum cutoff `k_cliff` (first k from which P_VAE/P_sim stays below 0.5) was 5, 11 and 14 for z = 64, 256 and 1024, against a rough degrees-of-freedom estimate sqrt(z/pi) of 4.5, 9 and 18. The cutoff moves to higher k as the latent grows, which is consistent with a latent bottleneck, but:
- **Unequal training budget (confound).** z=1024 was trained for 120 epochs and the others for 60, because z=1024 was still improving at epoch 60. So the z=1024 result mixes the effect of latent size with the effect of longer training. z=256 (best epoch 55 of 60) may also have been undertrained. I did not re-run with equal budgets.
- The z=1024 cutoff (14) is below the predicted 18, so the scaling is roughly consistent with the estimate, not exact. With three latent sizes and one seed, the estimate is a rough guide only.

### 4. Comparison with the Gaussian baseline
The z=256 and z=1024 samples beat the Gaussian baseline on the pixel distribution (W1 0.110 and 0.092 vs 0.132), but z=64 does not (0.173), and every VAE is far worse on the power spectrum (k<8 error 0.29 to 0.47 vs 0.02). This is a weak win on the pixel metric: the baseline is a Gaussian field, so it cannot be skewed or non-negative by construction (2.7% of its pixels have delta < -1). I did not compare against a stronger baseline such as a log-normal field.

### 5. Is the prior the problem?
Sampling z from a Gaussian fitted to the encoded training maps (fit on training maps only) raised the k=1 power ratio from 0.646 to 0.938 (z=64) and from 0.459 to 0.907 (z=256). For z=256 it also cut the k<8 error from 0.292 to 0.164. It did not help at k ≥ 16 (ratio 0.058 vs 0.040). So the prior mismatch explains the large-scale deficit but not the loss of fine structure. I did not run this test for z=1024.

### 6. Beta
At z=64, beta=0.1 was not better than beta=1.0 (k<8 error 0.544 vs 0.468; W1 0.185 vs 0.173).

## Limitations
2D only; first-order (Zel'dovich) gravity; one particle per cell, which leaves grid-like artefacts in voids; one parameter set (sigma_disp = 1.5); one seed; unequal training budget across latent sizes; Gaussian baseline only; the metrics (P(k), pixel distribution, skewness) do not show that the maps are physically correct. I do not call these maps realistic. They are structure-like fields from a first-order approximation.

## What I would do next
3D N-body outputs, larger boxes, conditioning on cosmological parameters, and a diffusion model.
