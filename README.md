[TDVP_README.md](https://github.com/user-attachments/files/32867657/TDVP_README.md)
# Optical conductivity of the extended Hubbard chain: DMRG + TDVP

`HDMRG_TDVP_production.jl` and `HDMRG_TDVP_Analysis.jl`. Units $\hbar = e = a = |t| = 1$.

## Workflow

1. Optionally, `HDMRG_TDVP_production.jl` with `TDVP = 0` computes only the ground state, to converge it in `chi_gs` first ([Ground state only](#ground-state-only)).
2. `HDMRG_TDVP_production.jl` computes the DMRG ground state $|0\rangle$, applies the current operator, evolves $J|0\rangle$ with TDVP and saves the current–current correlator to `data/tdvp_<tag>.jld2`.
3. `HDMRG_TDVP_Analysis.jl` reads every `data/tdvp_*.jld2`, Fourier transforms the correlator with a window of width $\eta$ into $\sigma(\omega)$, runs the [checks](#checks) and writes figures and a summary table to `analysis/`.


## Model and operators

Open chain of $L$ sites,

```math
H = -\sum_{l,\sigma}\bigl(c^\dagger_{l\sigma}c_{l+1,\sigma} + \text{h.c.}\bigr)
    + U\sum_l \bigl(n_{l\uparrow}-\tfrac12\bigr)\bigl(n_{l\downarrow}-\tfrac12\bigr)
    + V\sum_l \bigl(n_l-1\bigr)\bigl(n_{l+1}-1\bigr).
```

Relative to the usual $`U n_\uparrow n_\downarrow`$ convention, the particle–hole symmetric $U$ term lowers the energy by $U/4$ per site at half filling.

The polarization and the current are

```math
P = \sum_l \Bigl(l-\tfrac{L+1}{2}\Bigr) n_l, \qquad
J = i[H,P], \qquad
\tilde J \equiv -iJ = t\sum_{l,\sigma}\bigl(c^\dagger_{l\sigma}c_{l+1,\sigma} - \text{h.c.}\bigr),\quad t=-1.
```

$\tilde J$ is a real antisymmetric matrix. Only the kinetic term $T$ contributes to $[H,P]$, and $[P,\tilde J] = -T$. The origin of $P$ drops out of every correlator.

## Kubo formula

Following Takayoshi and Giamarchi [1], with $|0\rangle$ the ground state of energy $E_0$:

```math
\sigma(\omega) = \frac{1}{N\omega}\,\mathrm{Re}\int_0^\infty d\tau\, e^{i\omega\tau} C_{JJ}(\tau),
\qquad C_{JJ}(\tau) = \langle 0| J\, e^{-i(H-E_0)\tau} J |0\rangle,
```

```math
\sigma(\omega) = \frac{1}{N}\,\mathrm{Re}\int_0^\infty d\tau\, e^{i\omega\tau} C_{PJ}(\tau),
\qquad C_{PJ}(\tau) = 2\,\mathrm{Im}\,\langle 0| P\, e^{-i(H-E_0)\tau} J |0\rangle.
```

The two forms give the same $\sigma(\omega)$, and the $J$–$J$ form is the default. The $P$–$J$ form, switched on with `PJ = 1`, has no $1/\omega$ factor and so behaves better at small $\omega$. It costs one extra MPO contraction per step, and its correlator is known only on $`[0, t_{\max}]`$ because it cannot be time-doubled.

Integrating over frequency gives the f-sum rule

```math
\int_0^\infty \sigma(\omega)\, d\omega = -\frac{\pi \langle T\rangle}{2N},
```

with $\langle T\rangle$ the kinetic energy of $|0\rangle$, measured in the production run.

## Time evolution

The evolution starts from $`|\tilde\varphi(0)\rangle = \tilde J|0\rangle/\sqrt{C_0}`$, with $`C_0 = C_{JJ}(0) = \langle J^2\rangle`$. Since $H$, $\tilde J$ and $|0\rangle$ are real, $`|\tilde\varphi(0)\rangle`$ is a real vector and $`e^{-i(H-E_0)\tau}`$ is a symmetric matrix. Splitting $\tau = 2t$ then gives

```math
C_{JJ}(2t) = C_0 \sum_s \tilde\varphi_s(t)\,\tilde\varphi_s(t),
\qquad |\tilde\varphi(t)\rangle = e^{-i(H-E_0)t}|\tilde\varphi(0)\rangle,
```

a bilinear (not sesquilinear) contraction, computed as `inner(conj_mps(phi), phi)`. Evolving to $`t_{\max}`$ therefore gives $`C_{JJ}`$ on $`[0, 2t_{\max}]`$. A given spectral resolution then needs half the evolution time of a direct calculation, and it is the evolution time that makes the bond dimension, and with it the cost, grow.

The state is evolved by TDVP [2, 3] with $H - E_0$ as the MPO, which removes the global phase.

- Two-site TDVP while the bond dimension is below the cap $\chi$, so the MPS can grow; truncation set by `cutoff`.
- One-site TDVP once $\chi$ is reached: fixed bond dimension, no truncation, cheaper by roughly a factor $d = 4$ per bond.
- Local exponentials by Lanczos (`ishermitian=true`), stopping as soon as `tol = 1e-8` is met (`eager=true`), at most 15 Krylov vectors.
- `normalize=false` leaves the norm free, so $`\|\tilde\varphi(t)\|`$ is a check.

The ground state is found by DMRG in the sector $`(N, S_z)`$, starting from a random MPS (link dimension 10) built on a Néel state at half filling, or on evenly spread electrons otherwise. The sweep schedule (`get_dmrg_results` in `src/analysis/hubbard_dmrg.jl`) has at most 30 sweeps:

- sweeps 1–5: bond dimension 32, 64, 128, 256, 512, capped at $`\chi_{\rm gs}`$; noise $10^{-4}$;
- next sweeps: noise $`10^{-5}\cdot 2^{-n}`$, down to $10^{-8}$;
- last 15 sweeps: no noise;
- `cutoff = 1e-12`; stop when the energy changes by less than $10^{-7}$ between sweeps.

## Production script

```bash
julia -t 4 HDMRG_TDVP_production.jl L U V [N_total Sz dt tmax chi cutoff chi_gs PJ TDVP]
julia -t 4 HDMRG_TDVP_production.jl 64 4.0 0.0 64 0 0.05 20 400 1e-9 400
julia -t 4 HDMRG_TDVP_production.jl 64 4.0 0.0 64 0 0.05 20 400 1e-9 400 0 0   # ground state only
```
After the run starts, its status can be monitored with a `tail` call on the log, which is named by the tag:

```bash
tail -f logs/L64_U4.0_V0.0_N64_Sz0_dt0.05_T20.0_chi400.log
```

| argument | meaning | default |
|---|---|---|
| `L U V` | sites, on-site and nearest-neighbour interaction | required |
| `N_total` | electrons | `L` |
| `Sz` | $`(N_\uparrow - N_\downarrow)/2`$ | 0 |
| `dt` | TDVP step | 0.05 |
| `tmax` | evolution time (correlator reaches $`2t_{\max}`$) | 20 |
| `chi` | TDVP bond-dimension cap | 400 |
| `cutoff` | two-site TDVP truncation | 1e-9 |
| `chi_gs` | DMRG bond-dimension cap | `chi` |
| `PJ` | 1: also measure $`C_{PJ}`$ | 0 |
| `TDVP` | 0: ground state only (see below) | 1 |

Threads go to block-sparse contractions (BLAS on one thread). The ground state is cached in `states/gs_<tag>.jld2` and the evolution is checkpointed every 100 steps; a killed run resumes from the last checkpoint, and both files are deleted at the end. A run whose data file already exists is skipped.

The run writes `data/tdvp_<tag>.jld2`, with `tag = L<L>_U<U>_V<V>_N<N>_Sz<Sz>_dt<dt>_T<tmax>_chi<chi>`, and the log `logs/<tag>.log`. Everything logged is also printed to the terminal.

| key | content |
|---|---|
| `L U V N_total Sz_tot dt tmax χ cutoff χ_gs PJ` | run parameters |
| `E_dmrg`, `Ekin`, `C0` | $E_0$, $\langle T\rangle$, $\langle J^2\rangle$ |
| `times`, `times_JJ` | $t_k$ and $2t_k$ |
| `C_JJ` | $`C_{JJ}(2t_k)`$ |
| `C_PJ` | $`C_{PJ}(t_k)`$ (zeros unless `PJ = 1`) |
| `chi_t` | bond dimension of $`\tilde\varphi(t_k)`$ |
| `norm_end`, `t_tdvp` | $`\Vert\tilde\varphi(t_{\max})\Vert`$, TDVP wall time (s) |

### Ground state only

With `TDVP = 0` the script stops after the ground state, so the ground state can be converged in `chi_gs` before paying for the evolution. Run it for a few values of `chi_gs`, compare $E_0$, $\langle T\rangle$ and $C_0$, and use the smallest `chi_gs` beyond which they no longer change for the TDVP run. A larger `chi_gs` that gives a higher $E_0$ did not converge within its sweeps. `dt`, `tmax`, `chi`, `cutoff` and `PJ` are ignored but must still be given, since the arguments are positional.

```bash
julia -t 4 HDMRG_TDVP_production.jl 128 3.0 0.0 128 0 0.05 20 800 1e-9 400 0 0
julia -t 4 HDMRG_TDVP_production.jl 128 3.0 0.0 128 0 0.05 20 800 1e-9 500 0 0
grep -h "E = \|C0 =" logs/gs_L128_U3.0_*.log
```

Each run writes `data/gs_<tag>.jld2` and `logs/gs_<tag>.log`, with `tag = L<L>_U<U>_V<V>_N<N>_Sz<Sz>_chigs<chi_gs>`:

| key | content |
|---|---|
| `L U V N_total Sz_tot χ_gs` | run parameters |
| `E_dmrg`, `err_dmrg`, `chi_gs_final` | $E_0$, largest truncation error, final bond dimension |
| `Ekin`, `C0` | $\langle T\rangle$ and $\langle J^2\rangle$, from exact contractions |
| `t_gs` | DMRG wall time (s) |

The TDVP run computes its own ground state at the chosen `chi_gs`; it does not read these files. If `states/gs_<tag>.jld2` is left over from a TDVP run of the same tag with a different `chi_gs`, delete it, or that ground state is reused.

## Analysis script

```bash
julia HDMRG_TDVP_Analysis.jl [datadir eta omegaplot window]
julia HDMRG_TDVP_Analysis.jl data auto 10
```

`datadir` holds the `tdvp_*.jld2` files (default `data`). `omegaplot` is only the upper $\omega$ of the plots; the spectrum is always computed up to $\omega = 10 + U + 4|V|$. `window` is `gauss` (default) or `lorentz`.

The correlator is known only up to $`\tau_{\max} = 2t_{\max}`$, so before the transform (trapezoid rule on the saved grid) it is multiplied by

```math
W(\tau) = e^{-\eta^2\tau^2/2}\ \ (\texttt{gauss}) \qquad\text{or}\qquad W(\tau) = e^{-\eta\tau}\ \ (\texttt{lorentz}),
```

so that

```math
\sigma_{JJ}(\omega) = \frac{1}{N\omega}\,\mathrm{Re}\int_0^{2t_{\max}} d\tau\, e^{i\omega\tau}\, W(\tau)\, C_{JJ}(\tau),
\qquad
\sigma_{PJ}(\omega) = \frac{1}{N}\,\mathrm{Re}\int_0^{t_{\max}} d\tau\, e^{i\omega\tau}\, W(\tau)\, C_{PJ}(\tau),
```

the second only if $`C_{PJ}`$ was measured. $\sigma(\omega)$ then comes out convolved with a Gaussian of standard deviation $\eta$ (or a Lorentzian of half-width $\eta$), and $\eta$ is the frequency resolution.

The argument `eta` is a number, used as given, or `auto` (default):

```math
\eta = \max\Bigl(\eta_{\rm close},\ \frac{2\pi v}{L}\Bigr), \qquad
\eta_{\rm close} = \frac{\sqrt{2\ln 10^3}}{\tau_{\max}} \approx \frac{3.72}{\tau_{\max}}
\ \ \Bigl(\texttt{lorentz}:\ \frac{\ln 10^3}{\tau_{\max}}\Bigr), \qquad v = 2.
```

At $`\eta_{\rm close}`$ the window has fallen to $10^{-3}$ at $`\tau_{\max}`$; a smaller $\eta$ cuts the correlator off abruptly and $\sigma(\omega)$ rings. The second bound, $2\pi v/L$, is the level spacing of the finite chain, with $v = 2$ the largest charge velocity, and below it $\eta$ resolves individual finite-size levels instead of the continuum. Both bounds depend only on $`t_{\max}`$ and $L$, never on $\chi$. Runs of one system that differ only in $\chi$ therefore get the same $\eta$, and convergence in $\chi$ is judged at a fixed resolution rather than by raising $\eta$ until a low-$\chi$ run agrees with a higher one.

The script writes to `analysis/`, in the style of `figstyle.jl`:

- `tdvp_<tag>.{pdf,svg,png}`: (a) $`C_{JJ}(\tau)/C_{JJ}(0)`$, real and imaginary parts; (b) $\sigma(\omega)$ with its peaks marked.
- `sigma_U_L.._V.._N.._Sz..`: $\sigma(\omega)$ for the different $U$ at the same $`(L, V, N, S_z)`$, each $U$ at its largest $\chi$.
- `sigma_chi_L.._U.._V.._N.._Sz..`: $\sigma(\omega)$ for the different $\chi$ of one system, for convergence.
- `sigma_JGE2000`: comparison with Fig. 2 of [4] for $U = 3, 6, 12$ (see [Checks](#checks)).
- `tdvp_summary.csv`: parameters, $\eta$, $E_0$, $\langle T\rangle$, $C_0$, sum rules and target, final $\chi$, the correlator time at which $\chi$ was reached, peak positions (local maxima above 2% of the maximum).

## Checks

### In the production run

Each run logs these checks on lines marked `[Verification]`:

- the ground state has the requested quantum numbers (flux);
- $`C_{PJ}(0) = -\langle T\rangle`$ when `PJ = 1`, which tests $P$ and $\tilde J$;
- $`\vert C_{JJ}^{\rm doubled}(t_{\max}) - C_{JJ}^{\rm direct}(t_{\max})\vert / C_0`$, the direct one computed as $`\langle\tilde\varphi(0)|\tilde\varphi(t_{\max})\rangle`$. Without truncation the two agree exactly, so the difference measures the truncation error of the evolution;
- $`\Vert\tilde\varphi(t_{\max})\Vert = 1`$ up to truncation.

### In the analysis

- The sum rule is checked against the run's own $\langle T\rangle$.
- Fig. 2 of [4] gives $\sigma(\omega)$ of the half-filled chain from dynamical DMRG at $L = 128$, $U = 3, 6, 12$, with a Lorentzian $\eta = 0.1$. Their $\sigma_1 = \mathrm{Im}\,\chi(\omega + i\eta)/\omega$ is our `lorentz` window. Their curves, extracted from the vector figure of the arXiv version, are in `reference/JGE2000_fig2_U*.csv`. Lorentzian widths add on $\omega\sigma$, so their curve is broadened by a further Lorentzian to the smallest $\eta$ at which our window closes, $`\max(0.1, \ln 10^3/\tau_{\max})`$, and compared with ours at that $\eta$ for $\omega \ge 0.5$. All $U$ are drawn in one panel, ours as lines and theirs as open circles. For each $U$ the run with the largest $L$, then $\chi$, is used.
- Ground-state energies at $U = 4$ can be compared with the Bethe-ansatz solution of the infinite chain [5]. It gives $e_0 = -0.57373$ per site in the $`U n_\uparrow n_\downarrow`$ convention, which is $-1.57373$ here, and $\langle T\rangle/L = -0.9747$ by the Hellmann–Feynman theorem. Open chains differ by boundary corrections of order $1/L$.
- Convergence in bond dimension is judged from the $\chi$ runs of one system in the `sigma_chi_*` overlay, at the same (`auto`) $\eta$. Truncation shows up as $`\vert C_{JJ}\vert/C_0`$ growing at late $\tau$, as a large doubled-vs-direct difference, or as features that move or split with $\chi$.

## References

1. S. Takayoshi and T. Giamarchi, Eur. Phys. J. D **76**, 213 (2022).
2. J. Haegeman, C. Lubich, I. Oseledets, B. Vandereycken, and F. Verstraete, Phys. Rev. B **94**, 165116 (2016).
3. S. Paeckel *et al.*, Ann. Phys. **411**, 167998 (2019).
4. E. Jeckelmann, F. Gebhard, and F. H. L. Essler, Phys. Rev. Lett. **85**, 3910 (2000).   (Useful Hubbard comparisons)
5. E. H. Lieb and F. Y. Wu, Phys. Rev. Lett. **20**, 1445 (1968).
