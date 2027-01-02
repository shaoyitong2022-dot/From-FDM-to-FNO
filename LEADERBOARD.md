# Academic Computational Physics & AI4Science Solver Leaderboard

> **Automated Status**: All 20/20 Benchmarks Verified (100% PASS) | **Last Pulse**: `2027-01-02 04:10 UTC`  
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

Automated surveillance of newly published preprints covering Neural Operators, PINN improvements, and high-performance PDE solvers as of **2027-01-02 04:10 UTC**:

### 1. [HiQ-CEEN: High-order causality-enforced evolutional networks with quasi-Newton optimization for long-time integration of PDEs](http://arxiv.org/abs/2612.49831v1)
- **Authors**: Heechang Kim, Seojun Myeong, Jae Hyuk Lim et al. (2026-12-31)
- **Abstract Takeaway**: Causality-enforced evolutional networks (CEENs) improve physics-informed learning of time-dependent partial differential equations (PDEs) by enforcing temporal causality through sequential minimizatio...

### 2. [A Fourier-Based PINN-FNO Composite Solver for Fractional Advection-Diffusion: Toward Multi-Dimensional Problems](http://arxiv.org/abs/2612.49699v1)
- **Authors**: Tian Gong, Pengbo Xu, Lijing Zhao et al. (2026-12-31)
- **Abstract Takeaway**: High-dimensional fractional advection--diffusion problems are challenging because the fractional Laplacian introduces costly nonlocal interactions in physical space. We propose a Fourier-based PINN--F...

### 3. [Physics-Informed Neural Network for Temperature Estimation of Liquid Cooled Multi-Chip Packages](http://arxiv.org/abs/2612.49637v1)
- **Authors**: Hefei Xu, Zheng Liu (2026-12-31)
- **Abstract Takeaway**: The cost of high-fidelity computational fluid dynamics (CFD) simulations motivates temperature estimation with few training geometries. This study develops a quick temperature estimation method using ...

### 4. [BLEND-PINN: Bi-network Learning of Equation-wise Residual Weights for Hyperbolic Conservation and Balance Laws](http://arxiv.org/abs/2612.47922v1)
- **Authors**: Anju Bedwal, Naga Raju Gande, Alexander Heinlein (2026-12-30)
- **Abstract Takeaway**: Physics-informed neural networks (PINNs) represent the solution by a smooth function and penalize the strong-form residual pointwise, whereas solutions of hyperbolic conservation and balance laws may ...

### 5. [AI4Plasma IV: Surrogate-Assisted Multiobjective Optimization of Capacitively Coupled Plasma Processing](http://arxiv.org/abs/2612.47605v1)
- **Authors**: Hao Yang, Zhenyu Zou, Yufeng Wei (2026-12-30)
- **Abstract Takeaway**: In semiconductor manufacturing, the demand for high and spatially uniform etch rates across the wafer motivates efforts to maximize the mean ion flux while minimizing its radial nonuniformity. This re...

### 6. [Wireless AI for Science: Toward a New Paradigm for Wireless Research](http://arxiv.org/abs/2612.46209v1)
- **Authors**: Jie Xu, Zixiang Ren, Yuan Guo et al. (2026-12-29)
- **Abstract Takeaway**: Artificial intelligence (AI) for science (AI4Science) has recently achieved great success in mathematics, physics, chemistry, biology, and materials science, in which large language model (LLM) agents...

---

## 4. How to Reproduce Locally

```bash
git clone https://github.com/shaoyitong2022-dot/From-FDM-to-FNO.git
cd From-FDM-to-FNO
python benchmarks/run_all_benchmarks.py
python scripts/daily_radar_and_leaderboard.py
```

*Generated automatically by GitHub Actions workflow `.github/workflows/daily_leaderboard.yml`.*
