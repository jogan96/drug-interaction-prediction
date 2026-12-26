# Do drug interaction models know when they don't know?

Most published drug-drug interaction models are validated by splitting drug
*pairs* at random. Because a few thousand drugs generate a few hundred
thousand pairs, almost every drug in the test set has already been seen in
training inside some other pair. The model can score well by learning which
interactions each drug tends to have, without learning any chemistry.

That skill is worth nothing on a compound nobody has tested yet, which is
the only situation that matters when a new drug reaches the clinic.

This repository asks a second question that the field rarely asks: when the
model is wrong on an unseen drug, **does it know?**

A 2026 systematic review of graph-based DDI models found that only **4 of 60
studies (6.7%)** reported calibration or uncertainty at all.

## Status

**The numbers below come from a synthetic fixture, not from real DrugBank
data.** Harvard Dataverse, which hosts the Therapeutics Data Commons
benchmark, has been down for the winter break since 24 December and is due
back the week of 4 January 2027. The pipeline is built and validated against
data whose ground truth I set deliberately; the real benchmark run follows
when the host returns.

## The finding

Mean of three random seeds. Logistic regression on Morgan fingerprints and
RDKit descriptors, identical model under every split.

| split | accuracy | majority baseline | accuracy of its most confident 10% | mean confidence | ECE |
|---|---|---|---|---|---|
| `random_pair` | 0.319 | 0.110 | 0.519 | 0.425 | 0.107 |
| `cold_single` | 0.219 | 0.115 | 0.337 | 0.440 | 0.221 |
| `cold_both`  | **0.095** | **0.130** | **0.124** | 0.435 | 0.340 |

Three things happen as the test set gets honest.

**Accuracy falls by two thirds**, from 0.319 to 0.095.

**Confidence does not move**, 0.425 to 0.435. The model is equally sure when
it is right a third of the time and when it is right a tenth of the time.

**On fully novel pairs the model is worse than a constant guess.** 0.095
against a majority baseline of 0.130. Restricting to the predictions it is
most confident about does not rescue it: those score 0.124, still below the
baseline.
![Reliability diagram](results/reliability_seed0.png)

*Stated confidence against how often the model was actually right. The dashed line is perfect calibration; below it means overconfident. On `random_pair` the curve climbs, so confidence is informative. On `cold_both` it is flat around 0.1 whatever the model claims.*

## Why it matters

DDI models are deployed as prescribing alerts. Because clinicians ignore
alerts that fire too often, the standard fix is a confidence threshold:
only show the warning when the model is sure.

That design assumes confidence tracks correctness. On familiar drugs it
does — the most confident 10% of `random_pair` predictions score 0.519
against an overall 0.319. On a newly approved drug it does not. The
confidence a clinician would be relying on to decide whether to trust the
alert is the same 0.43 it always was, while the prediction behind it has
become worse than no model at all.

The reliability diagrams in `results/` show this directly. On
`random_pair` the curve climbs with confidence. On `cold_both` it is flat
around 0.1 whatever the model claims, and in two of three seeds it *falls*
in the highest-confidence bin.

## The three splits

| split | what the test set contains | what it measures |
|---|---|---|
| `random_pair` | pairs held out at random | the published number; both drugs almost always seen |
| `cold_single` | one drug never seen in training | a new drug meeting an existing formulary |
| `cold_both` | neither drug ever seen | whether the model learned chemistry or drugs |

Measured on the fixture, a `random_pair` test set of 4,000 pairs contained
**zero** pairs with a new drug in them. All 598 drugs appeared in training,
on average 67 times each.

Holding out 20% of drugs leaves roughly 4% of pairs testable, since both
ends of a pair must fall in the held-out set. That shrinkage is the price
of an honest test set and it is reported rather than smoothed over.

## The method was validated before it touched any data

The fixture has a known answer. Each drug carries two properties:

- a **structural** one, its logP bucket, computed from the molecule, so a
  model given fingerprints can in principle learn it
- a **propensity**, a random integer with no structural basis at all, which
  can only be exploited by having seen that specific drug before

60% of labels are driven by propensity, 40% by structure. So a cold split
should recover roughly the structural part and lose the rest, and that is
what the pipeline reports. If it had shown a cold split performing nearly
as well as a random one, the pipeline would have been lying.

Run `python 01_make_fixture.py` to regenerate it.
## Design decisions

**The model is deliberately plain.** The variable under test is the split,
so the estimator must not be a confounder. A graph neural network would
score higher and say nothing about the question. The same logistic
regression is trained under every regime and only the data division changes.

**Pair features are symmetric.** A drug pair has no natural order, so the
representation is the union and intersection of the two fingerprints, with
descriptors summed and absolute-differenced. Concatenating would make (A,B)
and (B,A) different inputs and let the model learn an ordering that does not
exist in the chemistry. `03_features.py` asserts this.

**Descriptors are standardised, fingerprints are not.** Molecular weight
runs into the hundreds while a fingerprint bit is 0 or 1. Unscaled, the
descriptor block dominates the gradient and the fingerprints contribute
nothing. During development this held the model near chance, which looks
like a finding and is a bug. The scaler is fitted on drugs rather than
pairs, so it cannot leak across a split.

**Every split is checked against what it promised.** `cold_both` asserts no
drug appears on both sides. `cold_single` asserts each test pair has exactly
one unseen drug, since the other is known by design. A cold split that
quietly leaks is worse than none, because it yields a reassuring number that
is wrong.

**Baselines run alongside every model.** With 20 imbalanced classes an
accuracy figure alone is uninterpretable, and the baseline is what turned
the `cold_both` result from "poor" into "worse than not modelling".

## Limitations

**The data is synthetic.** See Status above. Everything here is a validated
method awaiting the real benchmark.

**The cold_both test set is small**, around 800 pairs against 4,000 for the
random split, so its confidence intervals are wider. Three seeds were run
for this reason; the standard deviation on macro-F1 was about 0.002 against
an effect of 0.24.

**Cold-start collapse in DDI prediction is already documented.** This
reproduces it. The calibration measurement alongside it is the part the
field mostly omits.

**Features describe structure only.** Real interactions are often
pharmacokinetic, mediated by shared metabolic enzymes or transporters. A
model with no target or pathway information is working with part of the
picture, which is itself a reason to distrust a high random-split score.

## Running it

```bash
conda create -n ddi python=3.11 -y && conda activate ddi
pip install rdkit scikit-learn pandas scipy matplotlib

python 01_make_fixture.py     # synthetic data with planted ground truth
python 02_splits.py           # the three splits, with leakage assertions
python 03_features.py         # fingerprints and descriptors
python 04_calibration.py      # ECE, tested against a known answer
python 05_run.py 0            # full run, seed 0
```

| file | what it does |
|---|---|
| `01_make_fixture.py` | builds synthetic drugs and plants two kinds of signal |
| `02_splits.py` | random, cold-single and cold-both splits, each checked |
| `03_features.py` | Morgan fingerprints and RDKit descriptors, symmetric pairs |
| `04_calibration.py` | expected calibration error, reliability curves, top-decile accuracy |
| `05_run.py` | trains under every split, writes `results/` |
