# Rule table of the DAF report

The rule table of the paper (Table 2 of the main text; Supplementary Material, Section D.1) as implemented in
`daf/daf_report.py` (function names in brackets). Every reading of the paper is produced by these functions.

## Notation

A measure-then-decide system has a *measurement rule* g (chooses one candidate measurement from the initial data X_0) and a
*decision rule* h (maps X_0 and the chosen outcome Y_j to an action). The upgrade replaces (g_N, h_N) by (g_C, h_C). In the
Bayesian instance of the paper g_b is EVSI under model b (BMA-EVSI for the enlarged class) and h_b is the posterior Bayes
action of model b (the "decision model").

| Symbol | Meaning |
|---|---|
| N/N | nominal system: nominal measurement rule, nominal decision model |
| N/C | crossed system: nominal measurement rule, the class decides |
| C/N | crossed system: class measurement rule, the nominal model decides |
| C/C | class system (the upgrade) |
| S | positive loss scale passed by the caller, in the units of the losses; on the demand sources the no-measurement loss: mean realized loss of the no-measurement system of the Poisson nominal model on the same instances and setting (each setting has its own S); on the gas-sensor array S = 1 (one misclassification-cost unit) |
| Δ_total | (R̄_C/C − R̄_N/N)/S |
| D_N | (R̄_N/C − R̄_N/N)/S, decision effect at the nominal measurement |
| G_C | (R̄_C/C − R̄_N/C)/S, measurement effect when the class decides |
| G_N | (R̄_C/N − R̄_N/N)/S, measurement effect when the nominal model decides |
| D_C | (R̄_C/C − R̄_C/N)/S, decision effect at the class measurement |
| I | G_C − G_N = D_C − D_N, interaction |

The identity Δ_total = D_N + G_C = G_N + D_C is checked in every report. Decision-first path: (D_N, G_C); measurement-first
path: (G_N, D_C). A variant v is compared with N/N ((R̄_v − R̄_N/N)/S: does it gain on its own?) and with C/C
((R̄_v − R̄_C/C)/S: does it reproduce the upgrade?). Negative values are lower loss. All effects are in % of S.

## Applicability [`applicability`]

A crossed audit is possible only if (A1) each decision rule accepts any candidate measurement, (A2) the records contain the
outcome of every candidate measurement that either rule would choose, so that N/C and C/N can be evaluated, and (A3) the
realized loss of every action is computable. The caller aligns all loss vectors by instance ID, so that position i is the same
instance in every vector, and passes only systems that can be evaluated on every instance; it also states (A1). The code
checks that the four systems of the crossed comparison are present, that all vectors have equal length and that every loss is
finite; it cannot detect vectors of equal length in a different instance order. Otherwise the report is *not identifiable* and gives no reading.

## Candidate menu and complexity order [`MENU`]

| Order | System | Measurement rule | Decision model | Models |
|---|---|---|---|---|
| 1 | fixed last week x N | last candidate week | Poisson nominal | 1 |
| 2 | fixed last week x NB(10) | last candidate week | NB(10) nominal | 1 |
| 3 | N/N | EVSI | Poisson nominal | 1 |
| 4 | NB(10) nominal | EVSI of the NB(10) nominal model | NB(10) nominal | 1 |
| 5 | nominal without the trend | EVSI of the nominal model without the trend | nominal without the trend | 1 |
| 6 | nominal without the periodic term | EVSI of the nominal model without the periodic term | nominal without the periodic term | 1 |
| 7 | dispersion-only class | BMA-EVSI | dispersion-only class | 2 |
| 8 | curvature-only class | BMA-EVSI | curvature-only class | 3 |
| 9 | fixed last week x C | last candidate week | enlarged class | 6 |
| 10 | N/C | EVSI | enlarged class | 6 |
| 11 | C/N | BMA-EVSI | Poisson nominal | 6 |
| 12 | C/C | BMA-EVSI | enlarged class | 6 |

Complexity: the number of models fitted and updated per instance, then a fixed measurement rule ahead of a scored one, then the
nominal model before a new model. A system enters a report only when it was evaluated for that source and setting (for
M5 TX_1 and WI_1 at 4:1 the full-sample reports lack orders 7 and 8, the transfer menu also lacks order 9, and the
comparison on later records holds all twelve). The
gas-sensor audit (`gas/analyze.py`) passes its own menu.

## Units, margin and intervals

- Margin δ = 2% of S on the demand sources; 0.01 loss units on the gas-sensor array (S = 1 there).
- Intervals: percentile intervals of a cluster bootstrap (product clusters on the demand sources), 10,000 resamples,
  seed 20261129, S held fixed, one resample matrix per source shared by every contrast.
- Every contrast is reported at 95% and at 98.75%. A reading uses the reading level: 98.75% for the gift retail main
  analysis (reference prior, 4:1, two initial weeks, either model family), 95% for every other source and setting.
- [L, U] is the interval of a contrast at the reading level. "Beyond δ in the direction of the total" means U < −δ for a
  gain and L > δ for a harm.

## Total effect [`total_status`]

| Reading | Condition on [L, U] of Δ_total |
|---|---|
| gain | U < −δ |
| harm | L > δ |
| equivalent | −δ ≤ L and U ≤ δ |
| gain within margin | U < 0, otherwise |
| harm within margin | L > 0, otherwise |
| not detectable | otherwise |

The direction is gain for the two gain readings, harm for the two harm readings, none otherwise. The paper displays
*gain within margin* and *harm within margin* as *gain, margin unresolved* and *harm, margin unresolved*: the direction is
detected, and whether the size exceeds δ is not resolved.

## Module reading [`module_reading`]

With a direction (beyond δ in that direction):

| Reading | Condition | Implication for validation |
|---|---|---|
| decision model | D_N and D_C beyond δ; G_N and G_C not | validate (or reject) the decision-rule exchange |
| measurement rule | G_N and G_C beyond δ; D_N and D_C not | validate (or reject) the measurement-rule exchange |
| either module alone | D_N and G_N beyond δ | validate the simpler single exchange |
| joint replacement | neither D_N nor G_N beyond δ | assess the pair; neither single exchange establishes the total's direction beyond the margin; the label does not imply that both exchanges are needed |
| order-dependent | any other pattern | evaluate both modules together |

Without a direction: *offsetting* if, on one path, one step has L > δ and the other U < −δ (the total hides opposite
effects; check the variants); otherwise *none*.

## Flags [`audit`, field `flags`]

| Flag | Condition |
|---|---|
| interaction | the interval of I excludes zero |
| offsetting along the decision-first path | one of D_N, G_C has L > δ and the other U < −δ |
| offsetting along the measurement-first path | one of G_N, D_C has L > δ and the other U < −δ |

## Component variants [`audit`, field `variants`; `vs_class`]

- *Hidden component gain*: v − N/N has U < −δ while the total does not have U < −δ (validate the component, not the upgrade).
- v − C/C: *better than the class system* (U < −δ), *equivalent* (−δ ≤ L and U ≤ δ), *noninferior* (U < δ otherwise),
  *worse* (L > δ), *inconclusive* otherwise. When the total is a gain, an equivalent variant with fewer models than C/C is
  an *equivalent variant*, and a noninferior (or better) one a *simpler noninferior variant* (validate the variant in
  place of the upgrade).

## Reference measurement rule [`reference_status`]

The reference measurement rule takes the last candidate measurement (week 14 on the demand sources). For each decision model
with rows (N, NB(10), class), E = (R̄ of the scored measurement rule − R̄ of the reference measurement rule)/S, the scored measurement rule being EVSI for the
nominal models and BMA-EVSI for the class.

| Reading | Condition on [L, U] of E |
|---|---|
| measurement rule defect | L > δ (validate the reference measurement rule in place of the scored one) |
| reference rule suffices (paper: reference measurement rule suffices) | L ≥ −δ, not a defect (the reference measurement rule is noninferior on these records) |
| measurement rule adds value | U < −δ (the scored measurement rule is worth its cost) |
| inconclusive | otherwise |

## Recommended system [`audit`, field `recommended`]

Safe set: N/N and every system a of the audit with U(R̄_a − R̄_N/N) < δ. The recommended system is the first safe system in
complexity order whose contrast with the safe system of lowest mean loss has U < δ (that system itself qualifies). It is
reported with its number of models and its contrasts with that system, N/N and C/C.

## Shares

D_N/Δ_total and G_N/Δ_total (ratios of means with cluster-bootstrap intervals) are reported only when the total is a gain or
a harm beyond δ, so that no share divides by a total near zero. They enter no reading.

## Precedence

*Not identifiable* takes precedence over every other output; the module reading is given next, and the flags, the variant
labels and the reference measurement rule labels are listed with it. Several labels can hold at once.
