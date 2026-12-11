# Academic Computational Physics & AI4Science Solver Leaderboard

> **Automated Status**: All 20/20 Benchmarks Verified (100% PASS) | **Last Pulse**: `2026-12-11 12:55 UTC`  
> **Project Engine**: [From-FDM-to-FNO](https://github.com/shaoyitong2022-dot/From-FDM-to-FNO) | **Maintainer**: Yitong (SYSU Physics)

This leaderboard provides a transparent, empirical performance comparison across **Classical Finite Difference (FDM)**, **Physics-Informed Neural Networks (PINN)**, and **Fourier Neural Operators (FNO)** under identical physical initial-boundary value conditions.

---

## 1. Cross-Method Architectural Comparison Matrix

| Evaluation Dimension | Classical FDM (Barba/LeVeque) | Physics-Informed NN (PINN) | Fourier Neural Operator (FNO) |
|---|---|---|---|
| **Problem Scope** | Solves **1 instance** of boundary problem | Solves **1 instance** (forward or inverse) | Learns mapping over **function space** |
| **Evaluation Speed** | Milliseconds ($0.1\text{ms} \sim 215\text{ms}$) | Seconds ($8.5\text{s} \sim 19.8\text{s}$) | Milliseconds inference ($1.6\text{s}$ train, $<10\text{ms}$ eval) |
| **Exact Conservation** | **Strict** (Discrete flux conservation) | Approximate (Soft penalty in loss) | Approximate (Learned continuous kernel) |
| **Mesh Dependence** | Bound to discrete spatial grid $\Delta x$ | Continuous mesh-free collocation | **Mesh-Independent** (Zero-shot super-resolution) |
| **Optimal Industrial Role** | High-precision forward verification solver | Sparse data sensor fusion & inverse parameter recovery | Fast surrogate simulation, real-time control, digital twins |

---

## 2. Benchmark Regression Leaderboard (20/20 Passed)

| Track | Kernel ID | Physical Problem | Discretization / Method | Verification Metric / Criterion | Wall Time | Status |
|:---:|:---:|---|---|---|:---:|:---:|
| **FDM** | `Step 01` | 1D Linear Convection | Upwind (FTBS) | Bounded [1, 2]: max=2.00 | `0.8ms` | ✅ PASS |
| **FDM** | `Step 02` | 1D Non-Linear Convection | Upwind (FTBS, wave steepening) | Front Steeping: max=2.00 | `0.1ms` | ✅ PASS |
| **FDM** | `Step 03` | 1D Linear Diffusion | Centered (FTCS) | Rel L2 vs Exact: 1.02e-05 | `1.9ms` | ✅ PASS |
| **FDM** | `Step 04` | 1D Viscous Burgers | Cole-Hopf Benchmark | Rel L2 vs Cole-Hopf: 16.81% | `214.6ms` | ✅ PASS |
| **FDM** | `Step 05` | 2D Linear Convection | 2D Upwind (FTBS) | Max Bounded: max=1.98 | `2.5ms` | ✅ PASS |
| **FDM** | `Step 06` | 2D Coupled Convection | Vector Upwind | Coupled Advection: max_u=1.99 | `9.9ms` | ✅ PASS |
| **FDM** | `Step 07` | 2D Diffusion Equation | 2D Centered FTCS | Diffusive Decay: max=1.77 | `0.4ms` | ✅ PASS |
| **FDM** | `Step 08` | 2D Burgers Equation | Coupled Convection-Diff | Shock Decay: max_u=2.00 | `8.1ms` | ✅ PASS |
| **FDM** | `Step 09` | 2D Laplace Equation | 5-Point Relaxation | Rel L2 vs Series: 7.81% | `36.8ms` | ✅ PASS |
| **FDM** | `Step 10` | 2D Poisson Equation | Dual Source Poisson | Dipole Formation: span=[-0.05,0.05] | `2.1ms` | ✅ PASS |
| **FDM** | `Step 11` | 2D Cavity Flow (NS) | Chorin Projection Method | Primary Vortex: v_span=[-0.25,0.23] | `215.7ms` | ✅ PASS |
| **FDM** | `Step 12` | 2D Channel Flow (NS) | Periodic BC Pressure Grad | Parabolic Poiseuille: u_max=0.17 | `55.6ms` | ✅ PASS |
| **PINN** | `PINN 01` | Damped Harmonic (PyTorch) | Autograd + Collocation | Rel L2 Extrapolation: 28.90% | `19.8s` | ✅ PASS |
| **PINN** | `PINN 02` | 1D Poisson (DeepXDE) | Hessian Residual + BC | Max Abs Error: 3.54e-04 | `8.5s` | ✅ PASS |
| **PINN** | `PINN 03` | Harmonic Translation | PointSetBC + Anchors | Rel L2 Extrapolation: 29.22% | `17.3s` | ✅ PASS |
| **PINN** | `PINN 04` | Spatio-Temporal Burgers | GeometryXTime Shock | Shock Slope @ t=0.5: 2.82 | `11.3s` | ✅ PASS |
| **PINN** | `PINN 05` | 2D Poisson Capstone | DeepXDE vs FDM 5-pt | Rel L2 vs Exact: 10.08% | `16.2s` | ✅ PASS |
| **FNO** | `FNO 01` | 1D Spectral Conv Layer | Pure PyTorch rFFT-einsum | Invariance Discrepancy: 1.51e-07 | `65.9ms` | ✅ PASS |
| **FNO** | `FNO 02` | Diffusion Solution Operator | NeuralOperator FNO | 4x Zero-Shot Super-Res: 1.67% | `1.6s` | ✅ PASS |
| **FNO** | `FNO 03` | FDM Data Generator Bridge | Sign-Aware Upwind FDM | Viscous Dissipation: 75.92% | `164.1ms` | ✅ PASS |

---

## 3. Daily AI4Science & SciML Research Radar (arXiv Pulse)

Automated surveillance of newly published preprints covering Neural Operators, PINN improvements, and high-performance PDE solvers as of **2026-12-11 12:55 UTC**:

### 1. [Energy-Guided Functional Flow Matching for Soliton Generation](http://arxiv.org/abs/2612.17043v1)
- **Authors**: Alfredo Padilla-Loyola, Nicolás Valenzuela, Álvaro Márquez et al. (2026-12-10)
- **Abstract Takeaway**: We study energy-guided Functional Flow Matching for generating solutions of the Korteweg--de Vries equation. A Fourier Neural Operator parameterizes a velocity field that transports a Gaussian referen...

### 2. [HIAC: Historical Innovation-Aware Correction for Grid-to-Station Weather Forecasting](http://arxiv.org/abs/2612.16952v1)
- **Authors**: Wuyang Zhang, Jiahui Hang, Shuaiqi Niu et al. (2026-12-10)
- **Abstract Takeaway**: Accurate station-level weather forecasting supports renewable energy power forecasting and weather-related disaster warnings. Weather foundation models provide regional gridded forecasts, but station ...

### 3. [Distributed learning-based contraction observer for interconnected autonomous nonlinear systems](http://arxiv.org/abs/2612.16833v1)
- **Authors**: Yasmine Marani, Karl Henrik Johansson (2026-12-10)
- **Abstract Takeaway**: The challenges of nonlinear observer design carry over to the distributed setting, with additional layers of complexity. In both multi-agent systems and systems with distributed sensing, recovering th...

### 4. [Multi-physics-informed neural networks enable reliable hydrogen-flow prediction in proton exchange membrane water electrolysis](http://arxiv.org/abs/2612.16685v1)
- **Authors**: Mohammad Abdul Baseer, Alex Alisson Bandeira Santos, Prashant Kumar et al. (2026-12-10)
- **Abstract Takeaway**: Green hydrogen (GH2) production through proton exchange membrane water electrolysis (PEMWE) is important for low-carbon energy systems, yet accurate hydrogen (H2) output prediction remains challenging...

### 5. [Improving physics-informed reconstruction of unsteady flows with time-varying normalization](http://arxiv.org/abs/2612.16617v1)
- **Authors**: Shengbo Li, Yuanjun Dai, Dilong Guo et al. (2026-12-10)
- **Abstract Takeaway**: Variable transformation provides a simple yet effective approach to improving the performance of physics-informed neural networks (PINNs) without incurring additional computational costs. However, exi...

### 6. [Physics-informed calibration of the heavy-quarkonium potentials and a matched classical-quantum neural benchmark for the radial Schrödinger problem](http://arxiv.org/abs/2612.16017v1)
- **Authors**: Tariq Mahmooda, Alfredo Raya, Hassab Alla M. A. Mahmoudc et al. (2026-12-10)
- **Abstract Takeaway**: We calibrate 3 central q-qbar potentials and a Breit-Fermi spin-dependent extension against the c-cbar and b-bbar levels that lie below the open-flavor thresholds, using a differentiable finite-differ...

---

## 4. How to Reproduce Locally

```bash
git clone https://github.com/shaoyitong2022-dot/From-FDM-to-FNO.git
cd From-FDM-to-FNO
python benchmarks/run_all_benchmarks.py
python scripts/daily_radar_and_leaderboard.py
```

*Generated automatically by GitHub Actions workflow `.github/workflows/daily_leaderboard.yml`.*
