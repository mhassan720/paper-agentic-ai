# Data

No data is part of this repository. Every path in `configs/paths.yaml` is empty and every
command stops with the list of paths it still needs. `hiervulex check` prints that list for all
stages. There is no fallback, sample or synthetic replacement for a missing file.

Relative paths are resolved against the directory of the paths file.

## 1. Public vulnerability intelligence (`raw`)

`python scripts/download_data.py DIRECTORY` retrieves all of these from their publishers, checks
the NVD feeds against the published SHA-256 and prints the block to paste into the paths file.
`--update` later applies the NVD changes since the last run through the NVD API (set
`NVD_API_KEY` for the higher rate limit).

| Entry | File | Publisher |
|---|---|---|
| `nvd_dir` | one NVD JSON 2.0 file per year, 2019 to 2025 (`.json`, `.gz`, `.xz` or `.zip`; the year must be part of the name) | NIST NVD |
| `epss_csv` | EPSS daily score file used for the corpus | FIRST / Empirical Security |
| `epss_out_of_time_csv` | EPSS daily score file that covers the 2025 disclosures | FIRST / Empirical Security |
| `kev_json` | Known Exploited Vulnerabilities catalogue | CISA |
| `exploitdb_csv` | `files_exploits.csv` | Exploit Database |
| `cwe_xml` | CWE list, with the research view CWE-1000 (`.xml` or `.xml.zip`) | MITRE |
| `capec_file` | CAPEC list (`.xml`) or STIX 2.1 bundle (`.json`) | MITRE |
| `attack_stix` | ATT&CK enterprise STIX 2.1 bundle | MITRE |

NVD, EPSS and KEV change daily. The size of the corpus, the number of exploited vulnerabilities
and all results depend on the day the files were taken. `hiervulex prepare` writes the SHA-256 of
every file to `WORK_DIR/corpus/snapshot.json`, and every decision record carries a hash of it.

## 2. Generated organisational environment

The five organisational profiles of Section 6.2.2 are an environment *generator*, not a data file.
`hiervulex environment` draws the assets from the product popularity of your corpus, the parameters
in `configs/experiment.yaml` and `base_seed`, and writes them to `WORK_DIR/environment`.

## 3. Industrial use case (`use_case`)

The operator's records are confidential and have to be obtained from the operator. Experiment 5 runs
on any organisation that provides the files below as UTF-8 CSV with a header row. Additional columns
are ignored. A violation stops the run and names the file.

| Entry | Columns |
|---|---|
| `asset_inventory` | `asset_id` (unique), `subsystem`, `role`, `operating_system`, `lifecycle_status`, `criticality` (0 to 1), `segment` |
| `segments` | `segment`, `reach_factor` (0 to 1, Equation 3), `externally_reachable` (0/1) |
| `permitted_flows` | `source_segment`, `destination_segment` |
| `software_inventory` | `asset_id`, `vendor`, `product`, `version` (may be empty) |
| `control_coverage` | `asset_id` and one 0/1 column per control family: `network_segmentation`, `host_firewall`, `endpoint_protection`, `patch_management` |
| `change_history` | `change_id`, `asset_id`, `vendor`, `product`, `date` (ISO), `service_impact` (0/1, the change disrupted the service) |
| `alerts` | `alert_id`, `timestamp` (ISO, UTC), `asset_id`, `signature` |
| `triage_decisions` | `decision_id`, `timestamp`, `cve_id`, `asset_id`, `action` (`patch`, `compensate`, `defer`, `accept`), `priority_band` (`low`, `medium`, `high`, `very_high`), `recommendation_accepted` (0/1) |

`vendor` and `product` are compared with the CPE names of the NVD after lower-casing and unifying
spaces, hyphens and underscores. Segment names must differ from the five generated zones. Every triage
decision must refer to a pair of the use case, that is, a labelled vulnerability of the corpus whose
affected software runs on the asset.

## 4. Analyst review (`analyst_review`)

`hiervulex experiment 6 --part prepare-review` writes two files to `WORK_DIR/results/experiment6`:
`review_cases.json`, which is shown to the analyst, and `review_key.csv`, which is not. After the
session, record

- `case_records`: `case_id`, `condition` (`with` or `without`), `poisoned` (0/1), `decision` (`accept`,
  `modify`, `override`), `decision_time_s`, `handled_correctly` (0/1);
- `questionnaire`: `instrument` (`trust_in_automation`, `system_causability`,
  `explanation_satisfaction`), `item`, `response`, `reverse` (1 for reverse-keyed items, which are the
  first five of the trust scale of Jian et al.).

The three instruments use the scales 1 to 7, 1 to 5 and 1 to 5. The System Causability Scale is
reported as the sum of the responses divided by the maximum.

## 5. Observed outcomes (operation)

`hiervulex feedback FILE` expects one row per decision that was carried out:

| Column | Meaning |
|---|---|
| `pair_id` | `CVE-ID@asset_id` from the decision record |
| `applied_without_disruption` | s_p, 0/1 |
| `exploited` | s_e, 0/1, exploitation observed during the remediation window |
| `exposure_reduction` | s_r, 0 to 1, relative reduction of the exposure score |
| `accepted` | s_d, 0/1, the recommendation was accepted without override |

## 6. Base models (`models`)

Each entry is a local directory or a Hugging Face identifier. The gated models require the licence of
their publisher.

| Entry | Model of the paper | Used for |
|---|---|---|
| `llama_3_1_8b` | Llama 3.1 8B Instruct | task agents, Single-Agent, RAG-LLM |
| `mistral_7b` | Mistral-7B Instruct | Supervisor Agent, Table 13 |
| `llama_3_2_3b`, `qwen3_8b`, `gemma_3_12b` | Llama 3.2 3B, Qwen3 8B, Gemma 3 12B | Table 13 |
| `securebert` | SecureBERT | SecureBERT-CVE baseline |
| `embedding` | a sentence-transformers encoder | retrieval index of RAG-LLM |

The LoRA adapters are produced by `hiervulex train` and are not distributed.
