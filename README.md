# HierVulEx

Implementation of *A Hierarchical Secure Agentic AI Framework for Dynamic Cybersecurity Risk Assessment with
Explainable Informed Decision Making*.

HierVulEx prioritises vulnerabilities for a specific organisation with three language model agents in two tiers:

- the **Vulnerability Agent** scores the exploitation urgency of a CVE from NVD, EPSS, Exploit Database, CWE and ATT&CK;
- the **Contextual Awareness Agent** scores the exposure of one asset to that CVE and the risk of patching it;
- the **Supervisor Agent** receives both assessments after they have been verified, explains the decision and
  recommends a control category.

Risk synthesis, action selection and integrity verification are computed in code. Bandit policies learn the
reliability of each agent and the choice between patching, compensating, deferring and accepting. An Isolation Forest
watches the output of both task agents, and every recommendation carries SHAP, LIME, attention and counterfactual
explanations.

## What this repository does and does not contain

It contains the code, prompts and parameters. It contains **no data, no model weights, no adapters and no results**, and there
is no sample data to fall back on. Every path in [`configs/paths.yaml`](configs/paths.yaml) is empty and has to be set by
whoever runs the code. Without them each command stops and lists what is missing.

Results depend on the date of the public feeds, on the base models and, for Experiment 5 and Table 22, on records that
belong to the operator. Values that the paper leaves open are marked `[unstated]` in the configuration and explained in
[`docs/IMPLEMENTATION_NOTES.md`](docs/IMPLEMENTATION_NOTES.md).

### Status

The corpus, the environment and the baselines without a language model have been run on the public feeds. Training, gating, inference,
operation and the experiments have been exercised with small stand-ins for the LLMs, on reduced sizes and with the Transformers backend,
to test the code and not to obtain results. The full models, the vLLM backend and the operator's records have not been run with this
version, so the tables of the paper have not yet been regenerated with it.

## Installation

Python 3.10 or newer. Fine-tuning and inference of the 7B to 12B models need a CUDA GPU; the paper used one A100 with 40 GB.

```bash
git clone https://github.com/mhassan720/paper-agentic-ai.git
```

```bash
cd paper-agentic-ai
```

```bash
pip install -e ".[llm,dev]"
```

## Setting the paths

1. Download the public feeds. The script prints the values for the `raw` block.

   ```bash
   python scripts/download_data.py /path/to/data
   ```

2. Enter them in `configs/paths.yaml`, together with the base models and a `work_dir` for everything the code writes. To keep
   local paths out of version control, copy the file to `configs/paths.local.yaml` and pass
   `--paths configs/paths.local.yaml` to every command.

3. Check which stages can run.

   ```bash
   hiervulex check
   ```

The format of every file is described in [`docs/DATA.md`](docs/DATA.md).

## Reproducing the evaluation

`hiervulex reproduce` runs all stages in order and needs every path. The stages can also be run one at a time:

| Command | Phase or experiment | Output in `work_dir` |
|---|---|---|
| `hiervulex prepare` | Phase 1: corpus, labels, splits | `corpus/` |
| `hiervulex environment [--use-case]` | organisational environment, pairs, exposure ground truth | `environment/` |
| `hiervulex train --default` | Phase 2: four LoRA adapters, each gated against its base model | `adapters/` |
| `hiervulex train --all` | in addition the prompt variants and the models of Table 13 | `adapters/` |
| `hiervulex calibrate` | optional cross-validation of the bandit, utility and reward parameters | `calibration/` |
| `hiervulex experiment 1` | accuracy, ablation, label noise, 2025 records: Tables 8 to 10, Figure 3 | `results/experiment1/` |
| `hiervulex experiment 2` | adaptive decisions: Tables 11 to 15, Figures 4 to 6 | `results/experiment2/` |
| `hiervulex experiment 3` | integrity verification: Tables 16 and 17, Figures 7 and 8 | `results/experiment3/` |
| `hiervulex experiment 4` | scalability: Table 18 | `results/experiment4/` |
| `hiervulex experiment 5` | industrial use case: Tables 19 and 20, Figure 9 | `results/experiment5/` |
| `hiervulex experiment 6` | faithfulness and reasoning traces: Section 3.7, Table 21 | `results/experiment6/` |
| `hiervulex experiment 6 --part review` | analyst review: Table 22 | `results/experiment6/` |

Tables are written as CSV and LaTeX, figures as PDF and PNG together with their data. `--part` runs a single part of
Experiments 2 and 6. Agent outputs are stored, so repeating an experiment does not call the language models again. All
parameters are in [`configs/experiment.yaml`](configs/experiment.yaml).

## Using the framework

```bash
hiervulex assess --organisation use_case
```

This writes one decision record per vulnerability and asset, highest risk first, with the scores, confidences, trust flags,
explanations and the pairs that need human review. `--cve CVE-...` restricts the assessment to chosen vulnerabilities. The
framework recommends and never acts. Once outcomes are known, they update the policies:

```bash
hiervulex feedback outcomes.csv
```

## Tests

```bash
pytest
```

The tests check the equations against values worked out by hand, the statistics against reference implementations, and that no
command runs while a path is missing. They use no dataset and make no statement about the accuracy of the framework.

## Layout

```
configs/      paths.yaml (to be filled in), experiment.yaml, control_taxonomy.yaml, prompts/
docs/         DATA.md, IMPLEMENTATION_NOTES.md
scripts/      download_data.py
src/hiervulex/
  data/         feeds, normalisation, corpus, features
  environment/  assets, pairing, exposure, outcomes, threat shift, attack scenarios, use case
  agents/       prompts, inference backends, parsing and repair
  training/     targets, losses, LoRA fine-tuning, gate
  bandits/      Thompson Sampling, Discounted UCB, Sliding-Window UCB, comparators
  integrity/    Isolation Forest verification and the two simpler detectors
  explain/      SHAP, LIME, attention, counterfactuals, reasoning traces, faithfulness
  supervisor/   risk synthesis, action utility, decision records
  pipeline/     assessment, decision loop, calibration, operation
  baselines/    CVSS, CVSS+EPSS, XGBoost, SecureBERT, RAG-LLM, Single-Agent, Flat Multi-Agent, DQN
  evaluation/   metrics, statistical tests, tables and figures
  experiments/  one module per experiment
```
