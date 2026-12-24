# Implementation notes

How the text of the paper was turned into code where it leaves room for interpretation. Values marked
`[unstated]` in `configs/experiment.yaml` and `configs/control_taxonomy.yaml` are not given in the
paper. They are choices of this implementation. None was tuned towards a published performance figure;
the one value set to match the paper is the size limit of the environment (Section 3 below). Replace
them if you know the original value.

## 1. Where to find each part of the paper

| Paper | Code |
|---|---|
| Eq. 1, 2 (vulnerability and asset vectors) | `data/records.py`, `data/features.py` |
| Eq. 3 (exposure ground truth) | `environment/exposure.py`, `environment/pairing.py`, `data/versions.py` |
| Eq. 4 (SHAP), Eq. 5 (LIME), Eq. 6 (attention), Eq. 7 (counterfactual) | `explain/surrogate.py`, `lime.py`, `attention.py`, `counterfactual.py` |
| Structured reasoning traces, faithfulness tests | `explain/trace.py`, `explain/faithfulness.py` |
| Eq. 8 to 13, 16, 18, 26 (bandits) | `bandits/estimators.py`, `bandits/policies.py` |
| Eq. 14 to 20 (fine-tuning), gating | `training/` |
| Listings 1 to 3, schema validation, repair, retry | `configs/prompts/`, `agents/` |
| Eq. 21 to 23 (integrity verification) | `pipeline/loop.py`, `integrity/forest.py` |
| Eq. 24, 25 (synthesis, utility) | `supervisor/synthesis.py` |
| Eq. 27, 28 (reward, credit), Eq. 29 to 37 (outcomes, oracle, quality) | `environment/outcomes.py` |
| Phase 1, 2, 3, 4 | `hiervulex prepare` and `environment`, `train`, `assess`, `feedback` |
| Baselines of Section 6.2.5 | `baselines/` |
| Experiments 1 to 6 | `experiments/exp1_accuracy.py` to `exp6_explanations.py` |

## 2. Corpus and labels

- **Eligible records.** Published in the window, not rejected, with a CVSS 3.1 base score, a specific CWE,
  an EPSS score and at least one affected product. The NVD assessment is preferred over the vendor's.
- **Labels.** Positive: listed in KEV. Not exploited but EPSS >= 0.10: uncertain, excluded. Negatives are
  matched 10:1 on year, CWE family and vendor. The criteria are relaxed from the last to the first when a
  stratum runs out.
- **Outlier filter.** z > 3 on raw EPSS would select most of the exploited vulnerabilities, since EPSS is
  strongly skewed. The z-score is computed on the residual of logit(EPSS) after a linear fit on CVSS, the
  proof-of-concept flag and the disclosure year, so that it marks records whose EPSS does not fit their other
  fields. Records are flagged, not dropped (`outlier_action`).
- **Categorical fields.** CWE and technique enter the numeric encodings as their smoothed exploitation rate
  on the fine-tuning split (`prior_strength`).
- **Two EPSS files.** One daily file does not cover both the corpus window and the 2025 disclosures. The
  dates are not stated; the downloader uses the last day of 2024 and of 2025.

## 3. Organisational environment

- **Zones.** Reach is stated for `dmz_external` and `admin_tier`. The three intermediate values and the
  adjacency between zones are `[unstated]`.
- **Profiles.** The paper gives the composition of the whole population. The offsets of the five profiles are
  `[unstated]` and sum to zero, so the population keeps the published composition.
- **Assets per vulnerability.** Software is sampled by popularity, so a few products run on a large share of
  the assets and the pairing rule alone gives several hundred thousand pairs. `max_assets_per_vulnerability`
  keeps a random sample of ten matching assets, which gives the order of magnitude of Section 6.2.2. `null` removes
  the limit.
- **Software match.** 1 if the installed version is affected, 0.5 if only the product can be confirmed.
- **Control coverage.** Share of the control families relevant to the weakness class that are active. The classes
  follow Section 5.2; the CWE roots beyond the examples of the paper are `[unstated]`.
- **Regression risk.** The agent is trained on the disruption rate observed in the patch history, while outcomes
  are drawn from the true rate of the product. The agent never sees the latter.
- **Threat shift.** One cycle is one day (`days_per_cycle`), so labels follow the EPSS shift after 30 cycles.

## 4. Agents and fine-tuning

- **Prompts.** The listings are used verbatim without their explanatory NOTE lines, which address the reader.
  The revised prompts of Table 14 are described but not printed in the paper; the ones here follow that description. Three
  worked examples do not reliably fit into 1,024 tokens, so this variant has its own limit
  (`max_sequence_length_revised`). A longer instance stops the training instead of being cut.
- **Squared error on a generated score.** The score is text, so the loss uses the expected value of the score
  under the model's distribution over digit tokens. The cross-entropy of a class is the negative log-likelihood of
  its name. A completion loss with weight 1 teaches the JSON format (`completion_loss_weight`).
- **Contradiction check.** A score contradicts its reasoning if the text contains an intensifier of the opposite
  direction (`consistency_check`). A contradiction raises the anomaly flag of the agent.
- **Order of training.** Vulnerability Agent, Contextual Awareness Agent (which reads the fine-tuned risk score),
  Single-Agent, Supervisor Agent (which reads the packages of both). The epoch with the lowest validation loss is
  kept. An agent that does not improve on its base model on the calibration split is refused in Phase 3.
- **Confidence label of the Contextual Awareness Agent.** The paper derives it from the completeness of the asset record and
  the presence of relevant controls. It is the mean of the two: the share of known fields and the control coverage.
- **Supervisor labels.** Equation 25 evaluated on ground truth: KEV status for urgency, Equation 3 for exposure
  and the true disruption rate. Ground truth has no confidence, so both terms weigh the same.
- **Role of the generated decision.** Joint risk, utility and action always come from code (Sections 5.3.3 and
  5.3.4). A different action proposed by the Supervisor Agent is recorded as a flagged alternative.

## 5. Bandits

- **Arms.** Vulnerability Agent: CWE and EPSS quartile. Contextual Awareness Agent: zone and criticality bucket.
  Supervisor Agent: the four actions.
- **Confidence.** Equations 16 and 18 subtract normalised uncertainty. The bonus of a UCB arm is unbounded, and
  because the discounted count cannot exceed 1/(1 - gamma), clipping it at one would set the confidence of
  every arm to zero after a few hundred cycles. It is mapped with u/(1 + u).
- **Equation 26.** The index combines the utility of the current pair with the observed reward. The mean reward of
  an arm is corrected by the difference between the current utility and the mean utility of the cycles behind it.
  For a constant utility this is Equation 12.
- **Forced exploration.** Untried arms are tried first, in the order of their utility.
- **Fallback.** With one flagged agent the action set excludes `accept` (`fallback_actions`). With two flagged
  agents the pair is monitored and escalated, and the policy learns nothing from the cycle.
- **Escalation window.** After three deferrals of the same pair the action is `patch`.

## 6. Integrity verification and explanations

- **Calibration of delta.** The clean calibration outputs are replayed in order, with refitted reference functions and
  with flagged outputs leaving the window, exactly as in operation. delta is the smallest threshold with a false
  positive rate below 0.08 under these conditions. Calibrating on a window that also keeps
  the flagged outputs would exceed the target as soon as the exclusion rule is active. The rate on other data is measured, not guaranteed.
- **Refits.** The forest is refitted every 50 verified outputs (`refit_every`), the reference functions every 100
  assessments. The forest follows Liu et al. and is implemented in vectorised form; the tests compare it with
  scikit-learn.
- **Shapley values** enumerate all coalitions. Absent fields take their mean over the reference window.
- **Attention.** A separate forward pass with the Transformers library, because the serving engine does not return
  attention: mean over the tokens of a field, maximum over heads, mean over the last four layers, at the token from
  which the exposure score is generated.
- **Counterfactuals.** The admissible changes are enumerated and the cheapest one that brings the exposure below the
  medium band is returned. The four costs are `[unstated]`.
- **Risk bands** are read off Table 20.

## 7. Evaluation

- **Repetitions.** Decoding is greedy and the adapters are fixed, so the 20 runs are 20 stratified bootstrap resamples
  (Experiments 1, 4, 5) or 20 random streams (Experiments 2 and 3), shared by all systems.
- **Thresholds** maximise F1 on the calibration split and stay fixed everywhere, including the use case.
- **Score of a vulnerability.** Maximum joint risk over its pairs. Without an affected asset the urgency is used. If all
  pairs were halted the vulnerability is ranked first, because a human has to look at it.
- **Common random numbers.** All policies see the same draws of the outcome model. Regret is measured against the
  oracle action on the same draws, so single terms can be negative.
- **Recovery time.** First cycle after the shift at which the rolling accuracy is back within one standard deviation of
  its level before the shift.
- **Ablations** remove one component and keep the models and the threshold of the full system.
- **Random and static references.** `No MAB learning` uses fixed random confidences and random actions.
- **Experiment 4.** Every timing pass bypasses the store of completions. Models are loaded before the clock starts. The time
  of the explanation layer is part of the total; reading attention is listed as its own stage outside of it.
- **Experiment 5.** All labelled vulnerabilities are matched with the operator's inventory, and most of them belong to the
  training split. `table19_held_out` repeats the comparison on the evaluation split alone.
- **Tests.** Wilcoxon signed-rank tests are exact, or use 99,999 permutations if there are ties.

## 8. Stored intermediate results

Completions and attention weights are stored in `WORK_DIR/cache/outputs.sqlite`, keyed by prompt, base model and adapter
weights. The calibrated state is keyed by its inputs and by the source code. Deleting `WORK_DIR/cache` only costs time.
