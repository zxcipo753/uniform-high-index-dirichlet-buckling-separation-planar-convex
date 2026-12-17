# A Uniform High-Index Dirichlet--Buckling Separation for Planar Convex Domains

[Peiwei Wu](https://orcid.org/0009-0008-3096-1669) and [Qian Peng](https://orcid.org/0009-0009-2486-2485)  
Correspondence: [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)  
Version `1.1.0` · 2026-12-17 · MIT

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Citation](CITATION.cff) · [Repository](https://github.com/zxcipo753/uniform-high-index-dirichlet-buckling-separation-planar-convex)

## Main result

Let $\Omega$ be a nonempty bounded open convex set in the plane with perimeter $P$. Write $\lambda_j$ for its Dirichlet Laplacian eigenvalues and $\Lambda_j$ for its clamped buckling eigenvalues, both counted with multiplicity from index one. The counting functions use different endpoints:

$$
d(t)=\#\{j:\lambda_j<t\},\qquad b(t)=\#\{j:\Lambda_j\le t\}.
$$

There are absolute constants $c,R_0>0$ such that

$$
b(t)\ge 1,\quad P\sqrt t\ge R_0
\quad\Longrightarrow\quad d(t)-b(t)\ge cP\sqrt t.
$$

In particular, for absolute $a>0$ and $K<\infty$,

$$
\lambda_{k+\lceil a\sqrt{k}\rceil}(\Omega)<\Lambda_k(\Omega)\qquad(k\ge K).
$$

The constants are independent of the domain and non-effective. The disk shows that the order $\sqrt{k}$ is sharp. If the domain lies in a strip of width $w$ with $P/w\ge R_0/(\sqrt{2}\,\pi)$, then $\lambda_{k+1}<\Lambda_k$ for **every** $k\ge 1$. The strict all-index inequality is false in general: the unit disk has $\lambda_2=\Lambda_1$ and $\lambda_4=\Lambda_3$. Payne's conjecture (1955, p. 528) asks for the non-strict shift $\lambda_{k+1}\le\Lambda_k$ at every index.

## Guide to the proof

- **Sections 1–2.** Safarov's abstract index theorem for nested form domains accounts for the different endpoints, even at common eigenvalues. We realize the Dirichlet–buckling index as the positive index of $Q$ on entire Helmholtz waves.
- **Sections 3–6.** A three-chord billiard trajectory with four distinct contacts gives a positive space of waves. The estimates apply to arbitrary linear combinations.
- **Sections 7–9.** Separated wave families handle long domains with growing transverse size. For bounded transverse size, a periodic rectangle loses an interval of longitudinal frequencies. Compactness makes the conclusion uniform.

The proof uses neither a two-term Weyl law nor any numerical calculation. The bibliography is part of `main.tex`.

## Build and checks

From the repository root, build the PDF with Tectonic:

```sh
tectonic main.tex
```

The optional numerical experiments require Python 3, NumPy and SciPy. With these dependencies installed, run:

```sh
python3 verify/check_models.py
python3 verify/check_waves.py
```

`verify/check_models.py` compares disk and square counts with boundary and wave indices, including at spectral poles. It also checks the finite angle criterion and the strip estimate. `verify/check_waves.py` evaluates the flux and harmonic cost of reflected waves on the disk and square, including superpositions.

These are **finite model-consistency experiments**, not independent numerical verifications of the analytical proofs. Both scripts use the same finite reflection matrix (`chain` in `check_models.py`). For the reflected waves, `check_waves.py` discretizes the tangential-frequency integral with a rectangular window instead of using the smooth angular cutoff of Lemma 5.2.

## Independent companion papers

- Peiwei Wu and Qian Peng, [*The second and fourth Payne comparisons on planar convex domains*](https://doi.org/10.5281/zenodo.25319643), Zenodo, December 2026.
- Peiwei Wu and Qian Peng, [*A uniform perimeter deficit for the Dirichlet counting function on planar convex domains*](https://doi.org/10.5281/zenodo.25321093), Zenodo, December 2026.
