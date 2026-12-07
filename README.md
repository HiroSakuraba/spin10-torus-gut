# Spin(10) Torus GUT

Can two tiny extra dimensions help explain why quarks and leptons come in three families?

The electron, muon, and tau illustrate the pattern: they have the same electric charge but different masses. This project asks whether the geometry of extra dimensions and a magnetic field through them can explain why the pattern repeats three times.

## The idea

**Spin(10)** is a symmetry that can bring the strong, weak, and electromagnetic interactions into one framework at very high energies. In this model, two extra spatial dimensions form a torus, and points related by a half-turn are treated as the same point. The resulting space is called an *orbifold*, written $T^2/\mathbb{Z}_2$.

Magnetic flux through the torus determines how many particle wave patterns can exist at low energy. The rules for going around the torus and through the half-turn determine which patterns survive. Counting those patterns is only the first step: the full particle list also contains extra copies that must become heavy.

## How the benchmark leaves three families

The current draft gives the extra copies partners and introduces an interaction that makes the paired copies heavy. In the benchmark, the quark-doublet sector starts with nine candidate light modes and six partners. All six partners pair up, leaving three light combinations. The other quark and lepton sectors start with six candidates and three partners, again leaving three. The accompanying script constructs the pairing matrices and checks their ranks.

The draft uses those three surviving combinations for its quark and lepton mass fits and its proton-decay calculations, rather than assuming three families at the start.

## What the checks do and don't establish

- **Quantum consistency:** The proposed six-dimensional spectrum passes the bulk anomaly-factorization check. That does not by itself establish anomaly cancellation at each of the four fixed points of the orbifold.
- **Stability of the extra dimensions:** The draft gives a numerical minimum in a reduced model with two moduli, fields that describe aspects of the extra dimensions. The script checks stability against changes in those two variables. A full check must also account for the charged field that makes the extra particle copies heavy and any other omitted fluctuations.
- **Comparison with experiments:** The Higgs mass, quark and lepton fits, and five-channel proton-decay results are benchmarks under the draft's assumptions. They are not evidence that nature uses this model, and the proton-decay percentages are relative to the channels included in the calculation.

## Read the draft or run the checks

- [Current draft (LaTeX)](Magnetized%20T2z2%20Spin10%20Splitsusy%20Gut%20%281%29.tex)
- [Python verification script](Verify%20Magnetized%20T2z2%20Gut%20%281%29.py)

From the repository directory:

```sh
python -m pip install numpy scipy sympy
python "Verify Magnetized T2z2 Gut (1).py"
```

## Further reading

- [Split symmetries](https://arxiv.org/abs/1507.06819) develops the magnetized Spin(10) orbifold approach.
- [Proton decay in flux compactifications](https://arxiv.org/abs/1904.08810) shows how particle wavefunctions and mixing can change the expected decay channels.
