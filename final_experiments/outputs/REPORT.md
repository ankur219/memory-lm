# Cross-chunk and random-KV study

Seed 0. Results below are single-run observations.

## Cross-chunk prediction diagnostics

| Weight | Condition | Within | Cross | Cross CE | EOS | Valid predictions |
|---:|---|---:|---:|---:|---:|---:|
| 1 | normal | 1.0000 | 0.0167 | 4.1701 | 1.0000 | 1.0000 |
| 1 | reset | 1.0000 | 0.0170 | 4.1645 | 0.0000 | 1.0000 |
| 1 | shuffle | 1.0000 | 0.0167 | 4.1701 | 1.0000 | 1.0000 |
| 10 | normal | 1.0000 | 0.0180 | 4.1656 | 0.9983 | 0.9843 |
| 10 | reset | 1.0000 | 0.0183 | 4.1635 | 0.0000 | 1.0000 |
| 10 | shuffle | 1.0000 | 0.0180 | 4.1656 | 0.9983 | 0.9843 |
| 50 | normal | 1.0000 | 0.0010 | 4.1826 | 0.8917 | 0.0790 |
| 50 | reset | 1.0000 | 0.0123 | 4.1650 | 0.0000 | 1.0000 |
| 50 | shuffle | 1.0000 | 0.0010 | 4.1826 | 0.8897 | 0.0803 |
| 100 | normal | 0.9999 | 0.0170 | 4.1801 | 1.0000 | 1.0000 |
| 100 | reset | 0.9999 | 0.0187 | 4.1877 | 1.0000 | 1.0000 |
| 100 | shuffle | 0.9999 | 0.0163 | 4.1801 | 1.0000 | 1.0000 |

Each example has 31 within-chunk and one cross-chunk target. The source is at input position 32 and the predictor at 64 (zero-based). See diagnostics/agreements.csv, frequencies.csv, per-example CSVs and weight*.json for gradient audits.

| Weight | Gradient L2 to carried state | Updater gradient norm sum |
|---:|---:|---:|
| 1 | 0.00675449 | 0.0272634 |
| 10 | 0.000121133 | 0.00813463 |
| 50 | 0.000466311 | 0.00257809 |
| 100 | 0.127717 | 2.46846 |

At weight 50, EOS was predicted for 2763/3000 cross-chunk targets. EOS is outside the 64-symbol target vocabulary. This accounts for the unusually low unconditional accuracy without demonstrating systematic wrong-symbol retrieval. Gradient norms confirm a differentiable path on the audited minibatch, and the weighted-loss normalization was checked against an explicit calculation.

| Weight | Conditions | Prediction agreement | Correctness agreement |
|---:|---|---:|---:|
| 1 | normal / reset | 0.8727 | 0.9977 |
| 1 | normal / shuffle | 1.0000 | 1.0000 |
| 1 | reset / shuffle | 0.8727 | 0.9977 |
| 10 | normal / reset | 0.1657 | 0.9743 |
| 10 | normal / shuffle | 1.0000 | 1.0000 |
| 10 | reset / shuffle | 0.1657 | 0.9743 |
| 50 | normal / reset | 0.0790 | 0.9887 |
| 50 | normal / shuffle | 0.9967 | 1.0000 |
| 50 | reset / shuffle | 0.0803 | 0.9887 |
| 100 | normal / reset | 0.7530 | 0.9930 |
| 100 | normal / shuffle | 0.9790 | 0.9993 |
| 100 | reset / shuffle | 0.7543 | 0.9937 |

Agreement is computed per example. High correctness agreement near chance can coexist with different predictions.

## Linear probes

| Model | Split | Memory | Accuracy | CE |
|---|---|---|---:|---:|
| 1 | train | normal | 0.0156 | 4.2020 |
| 1 | validation | normal | 0.0160 | 4.2006 |
| 1 | test | normal | 0.0183 | 4.2083 |
| 1 | test | shuffle | 0.0183 | 4.2085 |
| 1 | test | zero | 0.0130 | 4.1614 |
| 10 | train | normal | 0.0161 | 4.1736 |
| 10 | validation | normal | 0.0203 | 4.1701 |
| 10 | test | normal | 0.0150 | 4.1782 |
| 10 | test | shuffle | 0.0150 | 4.1783 |
| 10 | test | zero | 0.0180 | 4.1613 |
| 50 | train | normal | 0.0157 | 4.2040 |
| 50 | validation | normal | 0.0163 | 4.2032 |
| 50 | test | normal | 0.0183 | 4.2077 |
| 50 | test | shuffle | 0.0180 | 4.2074 |
| 50 | test | zero | 0.0180 | 4.1616 |
| 100 | train | normal | 0.0172 | 4.1584 |
| 100 | validation | normal | 0.0163 | 4.1588 |
| 100 | test | normal | 0.0130 | 4.1596 |
| 100 | test | shuffle | 0.0130 | 4.1596 |
| 100 | test | zero | 0.0130 | 4.1604 |
| random | train | normal | 0.0172 | 4.1584 |
| random | validation | normal | 0.0163 | 4.1590 |
| random | test | normal | 0.0130 | 4.1595 |
| random | test | shuffle | 0.0130 | 4.1595 |
| random | test | zero | 0.0130 | 4.1595 |

Uniform guessing accuracy is 1/64 = 0.015625, with CE 4.1589.
The probe uses L2-regularized multinomial linear classification. Identical slots are verified on every example and represented by one slot scaled by sqrt(256), which is equivalent to minimum-norm linear classification on the flattened state. Failure to decode establishes only a lack of demonstrated linear decodability.

All 256 slots were exactly identical within each example for the cached features. The custom updater starts from identical zero slots and applies shared operations. This symmetry limits the distinct state represented by this configuration. It does not imply that every recurrent architecture has tied slots.

Normal test accuracies range from 1.30% to 1.83%, including the randomly initialized control. These probes provide no demonstrated linear decodability of the boundary token above the 1.56% uniform reference.

Full payloads were checked for overlap across the original and probe splits. No overlap was found.

## Random-KV

| Model | Pairs | Steps | Weight | Val accuracy | Test accuracy | Test CE | Random input value |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 4 | 5000 | 10 | 0.3186 | 0.3296 | 1.3420 | 0.2965 |
| baseline | 4 | 15000 | 10 | 0.3064 | 0.3072 | 2.0580 | 0.2965 |
| baseline | 4 | 15000 | 1 | 0.3110 | 0.3002 | 1.6784 | 0.2965 |

Protocol decision: `{   "success": false,   "reason": "No four-pair baseline reached 95% validation accuracy" }`.

The generator audit checked unique keys, answer correspondence and causal invariance to changes after the answer predictor. Validation curves and resumable checkpoints are stored under each run directory.

All three four-pair configurations failed the 95% validation gate. The best test accuracy was 32.96%, compared with 29.65% for random selection of an input value on the same test examples. The latter reference includes duplicate values. Longer training did not establish a strong full-attention positive control. As specified, 8/16-pair and compressed-model training was skipped.

## Methods and interpretation

Diagnostics use the original held-out Copy-32 examples. Probe splits use disjoint generator seed ranges, with 30,000/3,000/3,000 examples. Checkpoint weights are frozen. The probe uses Adam, LR 0.001, L2 penalty 0.0001, batch 512, up to 60 epochs, and validation-loss patience 8. A shuffled test uses a cyclic derangement. Random-KV retains the original easy setting of 16 keys and 16 values, batch 128, AdamW LR 0.001, weight decay 0.01, clipping 1, and dense next-token supervision. The 95% gate uses validation accuracy, with an independent test set. The random-input reference averages the fraction of input values equal to the answer, including duplicates. Original architecture defaults are supplied by make_config. Interventions and probes do not establish architectural impossibility.
