# BRUCE — Table 1 internal provenance and directory guide

**Scope:** historical manuscript Table 1, not a revised or independently validated result table. Audit date: 30 November 2026. Historical Git snapshot: `bc5aa40`.

Repository: [sr7849-sudo/BRUCE](https://github.com/sr7849-sudo/BRUCE). HPC root: `/scratch/sr7849/vlm_chem_eval`. Original backup: `/archive/sr7849/vlm_chem_eval_20260927.tar.gz`. Place this guide at the repository root so relative links work on GitHub and in VS Code.

## 1. Recovery status

The Table 1 trace report contains exact or displayed-rounding matches for all **171 cells across 19 model–dataset rows** (nine result columns, including direction). Nine CSVs contain matching candidates and 11 scripts reference known table sources. Match events are not unique cells. This establishes recoverability of saved values, not historical execution order, correct scoring, or proof that every number was computed from raw predictions.

Accuracy matches use half the displayed unit (0.005 percentage points); index matches use 0.0005. Near matches use 0.05 percentage points or 0.005 index units and are not used as evidence of exact recovery. Model aliases and unit conversion are heuristic.

## 2. Source registry (click to open files)

| ID | File | Role |
|---|---|---|
| M | [table4_master_summary.csv](outputs/advanced_metrics/table4_master_summary.csv) | Main consolidated table (historically called Table 4) |
| C | [perturb_scaling_compact.csv](outputs/advanced_metrics/perturb_scaling_compact.csv) | Clean/corruption condition accuracy |
| R | [full_rci_summary.csv](outputs/advanced_metrics/full_rci_summary.csv) | Condition-level RCI and components/weights |
| S | [full_rci_model_dataset_summary.csv](outputs/advanced_metrics/full_rci_model_dataset_summary.csv) | Model/dataset mean and maximum RCI |
| T | [spatial_traversal_rci.csv](outputs/advanced_metrics/spatial_traversal/spatial_traversal_rci.csv) | Condition-level traversal accuracy and T-RCI components |
| A | [mean_traversal_accuracy_summary.csv](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | Mean traversal accuracy |
| P | [pareto_traversal_robustness_map_values.csv](outputs/advanced_metrics/figures/pareto_traversal_robustness_map_values.csv) | Pareto traversal summary; includes saved GPT-4.1 MathVista mean |
| G | [gpt41_mathvista_manual_trci.csv](outputs/advanced_metrics/spatial_traversal/gpt41_mathvista_manual_trci.csv) | Supplementary GPT-4.1 MathVista traversal, 16 records |
| I | [internvl_mathvista_manual_trci.csv](outputs/advanced_metrics/spatial_traversal/internvl_mathvista_manual_trci.csv) | Supplementary InternVL MathVista traversal, 16 records |

## 3. Column definitions and where to look

| Paper column | Meaning / historical aggregation | Start here |
|---|---|---|
| A_CL | Clean accuracy, percent | M, C, R |
| A_CR | Mean nonclean corruption accuracy, percent | M, C, R |
| RCI_mu | Mean RCI across nonclean corruption conditions | M, S, R |
| RCI_max | Maximum RCI across nonclean conditions | M, S, R |
| A_T | Mean traversal accuracy at nonzero severity | A, P, T; supplementary G/I |
| T_mu | Mean T-RCI at nonzero severity | M, P, T; G/I |
| T_max | Maximum T-RCI at nonzero severity | M, P, T; G/I |
| W_D | Direction with highest mean T-RCI | M, T; G/I |
| W_T | Mean T-RCI for that worst direction | M, T; G/I |

Direction keys: RL = right-to-left; LR = left-to-right; BU = bottom-up; TD = top-down. Standard traversal aggregation excludes severity zero and usually uses 16 nonzero states (four directions × four severities). Verify completeness per cohort.

## 4. Cell-by-cell lookup for the submitted table

Each cell below contains the **published value** and a clickable source ID. The source is selected from actual exact/rounded matches in `cell_matches.tsv`, prioritizing consolidated summaries for readability. Other matching sources may exist. The selected source is a lookup recommendation, not a claim of unique provenance. See section 5 for the exact recovered value and aggregation method.

### MMJEE-Chemistry-MCQ

| Model | A_CL | A_CR | RCI_mu | RCI_max | A_T | T_mu | T_max | W_D | W_T |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| ChemVLM-8B | 15.22 [M](outputs/advanced_metrics/table4_master_summary.csv) | 18.75 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.250 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.361 [M](outputs/advanced_metrics/table4_master_summary.csv) | 6.52 [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | 0.395 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.680 [M](outputs/advanced_metrics/table4_master_summary.csv) | RL [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.479 [M](outputs/advanced_metrics/table4_master_summary.csv) |
| Claude Opus (paper: 4.7) | 0.00 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.82 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.298 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.300 [M](outputs/advanced_metrics/table4_master_summary.csv) | 13.59 [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | 0.324 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.561 [M](outputs/advanced_metrics/table4_master_summary.csv) | RL [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.349 [M](outputs/advanced_metrics/table4_master_summary.csv) |
| GPT-4.1 | 21.74 [M](outputs/advanced_metrics/table4_master_summary.csv) | 20.79 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.312 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.541 [M](outputs/advanced_metrics/table4_master_summary.csv) | 12.91 [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | 0.501 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.707 [M](outputs/advanced_metrics/table4_master_summary.csv) | BU [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.564 [M](outputs/advanced_metrics/table4_master_summary.csv) |
| Gemini 3.5 Flash | 6.52 [M](outputs/advanced_metrics/table4_master_summary.csv) | 6.39 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.339 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.520 [M](outputs/advanced_metrics/table4_master_summary.csv) | 1.22 [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | 0.424 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.770 [M](outputs/advanced_metrics/table4_master_summary.csv) | LR [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.725 [M](outputs/advanced_metrics/table4_master_summary.csv) |
| InternVL2.5-8B | 21.74 [M](outputs/advanced_metrics/table4_master_summary.csv) | 23.19 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.263 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.311 [M](outputs/advanced_metrics/table4_master_summary.csv) | 7.86 [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | 0.311 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.366 [M](outputs/advanced_metrics/table4_master_summary.csv) | LR [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.316 [M](outputs/advanced_metrics/table4_master_summary.csv) |
| LLaVA-NeXT-Mistral-7B | 10.87 [M](outputs/advanced_metrics/table4_master_summary.csv) | 12.23 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.272 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.414 [M](outputs/advanced_metrics/table4_master_summary.csv) | 18.61 [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | 0.323 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.670 [M](outputs/advanced_metrics/table4_master_summary.csv) | RL [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.386 [M](outputs/advanced_metrics/table4_master_summary.csv) |
| Qwen2.5-VL-72B-Instruct | 13.04 [M](outputs/advanced_metrics/table4_master_summary.csv) | 17.80 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.254 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.384 [M](outputs/advanced_metrics/table4_master_summary.csv) | 14.40 [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | 0.342 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.563 [M](outputs/advanced_metrics/table4_master_summary.csv) | TD [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.387 [M](outputs/advanced_metrics/table4_master_summary.csv) |

### MathVista-MCQ

| Model | A_CL | A_CR | RCI_mu | RCI_max | A_T | T_mu | T_max | W_D | W_T |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| GPT-4.1 | 60.19 [M](outputs/advanced_metrics/table4_master_summary.csv) | 58.16 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.149 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.184 [M](outputs/advanced_metrics/table4_master_summary.csv) | 59.69 [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | 0.194 [P](outputs/advanced_metrics/figures/pareto_traversal_robustness_map_values.csv) | 0.304 [P](outputs/advanced_metrics/figures/pareto_traversal_robustness_map_values.csv) | RL [G](outputs/advanced_metrics/spatial_traversal/gpt41_mathvista_manual_trci.csv) | 0.201 [G](outputs/advanced_metrics/spatial_traversal/gpt41_mathvista_manual_trci.csv) |
| Gemini 3.5 Flash | 32.00 [M](outputs/advanced_metrics/table4_master_summary.csv) | 34.50 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.199 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.254 [M](outputs/advanced_metrics/table4_master_summary.csv) | 11.38 [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | 0.320 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.470 [M](outputs/advanced_metrics/table4_master_summary.csv) | LR [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.342 [M](outputs/advanced_metrics/table4_master_summary.csv) |
| InternVL2.5-8B | 71.85 [M](outputs/advanced_metrics/table4_master_summary.csv) | 69.35 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.120 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.195 [M](outputs/advanced_metrics/table4_master_summary.csv) | 34.44 [I](outputs/advanced_metrics/spatial_traversal/internvl_mathvista_manual_trci.csv) | 0.538 [I](outputs/advanced_metrics/spatial_traversal/internvl_mathvista_manual_trci.csv) | 0.632 [I](outputs/advanced_metrics/spatial_traversal/internvl_mathvista_manual_trci.csv) | RL [I](outputs/advanced_metrics/spatial_traversal/internvl_mathvista_manual_trci.csv) | 0.547 [I](outputs/advanced_metrics/spatial_traversal/internvl_mathvista_manual_trci.csv) |
| LLaVA-NeXT-Mistral-7B | 32.41 [M](outputs/advanced_metrics/table4_master_summary.csv) | 32.41 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.203 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.203 [M](outputs/advanced_metrics/table4_master_summary.csv) | 38.84 [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | 0.249 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.310 [M](outputs/advanced_metrics/table4_master_summary.csv) | LR [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.256 [M](outputs/advanced_metrics/table4_master_summary.csv) |
| Qwen2.5-VL-72B-Instruct | 69.63 [M](outputs/advanced_metrics/table4_master_summary.csv) | 68.62 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.108 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.173 [M](outputs/advanced_metrics/table4_master_summary.csv) | 63.50 [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | 0.211 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.305 [M](outputs/advanced_metrics/table4_master_summary.csv) | LR [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.218 [M](outputs/advanced_metrics/table4_master_summary.csv) |

### ScienceQA-Chemistry

| Model | A_CL | A_CR | RCI_mu | RCI_max | A_T | T_mu | T_max | W_D | W_T |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| ChemVLM-8B | 77.66 [M](outputs/advanced_metrics/table4_master_summary.csv) | 73.74 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.114 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.220 [M](outputs/advanced_metrics/table4_master_summary.csv) | 42.49 [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | 0.269 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.504 [M](outputs/advanced_metrics/table4_master_summary.csv) | TD [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.294 [M](outputs/advanced_metrics/table4_master_summary.csv) |
| Claude Opus (paper: 4.7) | 58.51 [M](outputs/advanced_metrics/table4_master_summary.csv) | 43.55 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.348 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.522 [M](outputs/advanced_metrics/table4_master_summary.csv) | 68.68 [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | 0.246 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.384 [M](outputs/advanced_metrics/table4_master_summary.csv) | LR [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.282 [M](outputs/advanced_metrics/table4_master_summary.csv) |
| GPT-4.1 | 85.11 [M](outputs/advanced_metrics/table4_master_summary.csv) | 80.25 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.100 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.284 [M](outputs/advanced_metrics/table4_master_summary.csv) | 69.95 [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | 0.242 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.402 [M](outputs/advanced_metrics/table4_master_summary.csv) | RL [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.306 [M](outputs/advanced_metrics/table4_master_summary.csv) |
| Gemini 3.5 Flash | 58.00 [M](outputs/advanced_metrics/table4_master_summary.csv) | 53.50 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.195 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.307 [M](outputs/advanced_metrics/table4_master_summary.csv) | 18.38 [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | 0.427 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.745 [M](outputs/advanced_metrics/table4_master_summary.csv) | RL [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.526 [M](outputs/advanced_metrics/table4_master_summary.csv) |
| InternVL2.5-8B | 85.11 [M](outputs/advanced_metrics/table4_master_summary.csv) | 84.04 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.065 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.128 [M](outputs/advanced_metrics/table4_master_summary.csv) | 42.75 [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | 0.373 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.550 [M](outputs/advanced_metrics/table4_master_summary.csv) | RL [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.473 [M](outputs/advanced_metrics/table4_master_summary.csv) |
| LLaVA-NeXT-Mistral-7B | 39.36 [M](outputs/advanced_metrics/table4_master_summary.csv) | 39.36 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.182 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.182 [M](outputs/advanced_metrics/table4_master_summary.csv) | 46.88 [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | 0.259 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.356 [M](outputs/advanced_metrics/table4_master_summary.csv) | RL [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.276 [M](outputs/advanced_metrics/table4_master_summary.csv) |
| Qwen2.5-VL-72B-Instruct | 87.23 [M](outputs/advanced_metrics/table4_master_summary.csv) | 84.18 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.073 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.120 [M](outputs/advanced_metrics/table4_master_summary.csv) | 71.28 [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | 0.227 [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.412 [M](outputs/advanced_metrics/table4_master_summary.csv) | RL [M](outputs/advanced_metrics/table4_master_summary.csv) | 0.269 [M](outputs/advanced_metrics/table4_master_summary.csv) |

## 5. Detailed cell evidence

The following expandable tables record the selected source, its saved or derived value, and the trace method. CSV record numbers are audit record indices, not physical line numbers (quoted multiline fields can span lines).

<details>
<summary>mmjee — individual cell trace</summary>

| Model | Metric | Paper | Saved/derived | Source | Method |
|---|---|---:|---|---|---|
| chemvlm | ACL | 15.22 | 15.217 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 1; as_saved |
| chemvlm | ACR | 18.75 | 18.75 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 1; as_saved |
| chemvlm | RCI_mean | 0.250 | 0.25 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 1; as_saved |
| chemvlm | RCI_max | 0.361 | 0.361 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 1; as_saved |
| chemvlm | AT | 6.52 | 6.52 | [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | CSV record 1; as_saved |
| chemvlm | T_mean | 0.395 | 0.395 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 1; as_saved |
| chemvlm | T_max | 0.680 | 0.68 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 1; as_saved |
| chemvlm | WD | RL | righttoleft | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 1; direction |
| chemvlm | WT | 0.479 | 0.479 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 1; as_saved |
| claude | ACL | 0.00 | 0.0 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 2; as_saved |
| claude | ACR | 0.82 | 0.815 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 2; as_saved |
| claude | RCI_mean | 0.298 | 0.298 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 2; as_saved |
| claude | RCI_max | 0.300 | 0.3 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 2; as_saved |
| claude | AT | 13.59 | 13.59 | [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | CSV record 3; as_saved |
| claude | T_mean | 0.324 | 0.324 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 2; as_saved |
| claude | T_max | 0.561 | 0.561 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 2; as_saved |
| claude | WD | RL | righttoleft | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 2; direction |
| claude | WT | 0.349 | 0.349 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 2; as_saved |
| gpt | ACL | 21.74 | 21.739 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 3; as_saved |
| gpt | ACR | 20.79 | 20.788 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 3; as_saved |
| gpt | RCI_mean | 0.312 | 0.312 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 3; as_saved |
| gpt | RCI_max | 0.541 | 0.541 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 3; as_saved |
| gpt | AT | 12.91 | 12.91 | [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | CSV record 9; as_saved |
| gpt | T_mean | 0.501 | 0.501 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 3; as_saved |
| gpt | T_max | 0.707 | 0.707 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 3; as_saved |
| gpt | WD | BU | bottomup | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 3; direction |
| gpt | WT | 0.564 | 0.564 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 3; as_saved |
| gemini | ACL | 6.52 | 6.522 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 4; as_saved |
| gemini | ACR | 6.39 | 6.386 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 4; as_saved |
| gemini | RCI_mean | 0.339 | 0.339 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 4; as_saved |
| gemini | RCI_max | 0.520 | 0.52 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 4; as_saved |
| gemini | AT | 1.22 | 1.22 | [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | CSV record 6; as_saved |
| gemini | T_mean | 0.424 | 0.424 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 4; as_saved |
| gemini | T_max | 0.770 | 0.77 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 4; as_saved |
| gemini | WD | LR | lefttoright | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 4; direction |
| gemini | WT | 0.725 | 0.725 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 4; as_saved |
| internvl | ACL | 21.74 | 21.739 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 5; as_saved |
| internvl | ACR | 23.19 | 23.188 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 5; as_saved |
| internvl | RCI_mean | 0.263 | 0.263 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 5; as_saved |
| internvl | RCI_max | 0.311 | 0.311 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 5; as_saved |
| internvl | AT | 7.86 | 7.86 | [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | CSV record 13; as_saved |
| internvl | T_mean | 0.311 | 0.311 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 5; as_saved |
| internvl | T_max | 0.366 | 0.366 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 5; as_saved |
| internvl | WD | LR | lefttoright | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 5; direction |
| internvl | WT | 0.316 | 0.316 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 5; as_saved |
| llava | ACL | 10.87 | 10.87 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 6; as_saved |
| llava | ACR | 12.23 | 12.228 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 6; as_saved |
| llava | RCI_mean | 0.272 | 0.272 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 6; as_saved |
| llava | RCI_max | 0.414 | 0.414 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 6; as_saved |
| llava | AT | 18.61 | 18.61 | [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | CSV record 16; as_saved |
| llava | T_mean | 0.323 | 0.323 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 6; as_saved |
| llava | T_max | 0.670 | 0.67 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 6; as_saved |
| llava | WD | RL | righttoleft | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 6; direction |
| llava | WT | 0.386 | 0.386 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 6; as_saved |
| qwen | ACL | 13.04 | 13.043 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 7; as_saved |
| qwen | ACR | 17.80 | 17.799 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 7; as_saved |
| qwen | RCI_mean | 0.254 | 0.254 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 7; as_saved |
| qwen | RCI_max | 0.384 | 0.384 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 7; as_saved |
| qwen | AT | 14.40 | 14.4 | [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | CSV record 19; as_saved |
| qwen | T_mean | 0.342 | 0.342 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 7; as_saved |
| qwen | T_max | 0.563 | 0.563 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 7; as_saved |
| qwen | WD | TD | topdown | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 7; direction |
| qwen | WT | 0.387 | 0.387 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 7; as_saved |

</details>

<details>
<summary>mathvista — individual cell trace</summary>

| Model | Metric | Paper | Saved/derived | Source | Method |
|---|---|---:|---|---|---|
| gpt | ACL | 60.19 | 60.185 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 9; as_saved |
| gpt | ACR | 58.16 | 58.16 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 9; as_saved |
| gpt | RCI_mean | 0.149 | 0.149 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 9; as_saved |
| gpt | RCI_max | 0.184 | 0.184 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 9; as_saved |
| gpt | AT | 59.69 | 59.69 | [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | CSV record 8; as_saved |
| gpt | T_mean | 0.194 | 0.194 | [P](outputs/advanced_metrics/figures/pareto_traversal_robustness_map_values.csv) | CSV record 18; as_saved |
| gpt | T_max | 0.304 | 0.304 | [P](outputs/advanced_metrics/figures/pareto_traversal_robustness_map_values.csv) | CSV record 18; as_saved |
| gpt | WD | RL | righttoleft | [G](outputs/advanced_metrics/spatial_traversal/gpt41_mathvista_manual_trci.csv) | aggregate severity>0; n=16; direction |
| gpt | WT | 0.201 | 0.20110033505011904 | [G](outputs/advanced_metrics/spatial_traversal/gpt41_mathvista_manual_trci.csv) | aggregate severity>0; n=16; as_saved |
| gemini | ACL | 32.00 | 32.0 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 10; as_saved |
| gemini | ACR | 34.50 | 34.5 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 10; as_saved |
| gemini | RCI_mean | 0.199 | 0.199 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 10; as_saved |
| gemini | RCI_max | 0.254 | 0.254 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 10; as_saved |
| gemini | AT | 11.38 | 11.38 | [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | CSV record 5; as_saved |
| gemini | T_mean | 0.320 | 0.32 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 10; as_saved |
| gemini | T_max | 0.470 | 0.47 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 10; as_saved |
| gemini | WD | LR | lefttoright | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 10; direction |
| gemini | WT | 0.342 | 0.342 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 10; as_saved |
| internvl | ACL | 71.85 | 71.852 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 11; as_saved |
| internvl | ACR | 69.35 | 69.352 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 11; as_saved |
| internvl | RCI_mean | 0.120 | 0.12 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 11; as_saved |
| internvl | RCI_max | 0.195 | 0.195 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 11; as_saved |
| internvl | AT | 34.44 | 34.4375 | [I](outputs/advanced_metrics/spatial_traversal/internvl_mathvista_manual_trci.csv) | aggregate severity>0; n=16; as_saved |
| internvl | T_mean | 0.538 | 0.5377765660977263 | [I](outputs/advanced_metrics/spatial_traversal/internvl_mathvista_manual_trci.csv) | aggregate severity>0; n=16; as_saved |
| internvl | T_max | 0.632 | 0.6315595514417774 | [I](outputs/advanced_metrics/spatial_traversal/internvl_mathvista_manual_trci.csv) | aggregate severity>0; n=16; as_saved |
| internvl | WD | RL | righttoleft | [I](outputs/advanced_metrics/spatial_traversal/internvl_mathvista_manual_trci.csv) | aggregate severity>0; n=16; direction |
| internvl | WT | 0.547 | 0.5468617232175343 | [I](outputs/advanced_metrics/spatial_traversal/internvl_mathvista_manual_trci.csv) | aggregate severity>0; n=16; as_saved |
| llava | ACL | 32.41 | 32.407 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 12; as_saved |
| llava | ACR | 32.41 | 32.407 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 12; as_saved |
| llava | RCI_mean | 0.203 | 0.203 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 12; as_saved |
| llava | RCI_max | 0.203 | 0.203 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 12; as_saved |
| llava | AT | 38.84 | 38.84 | [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | CSV record 15; as_saved |
| llava | T_mean | 0.249 | 0.249 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 12; as_saved |
| llava | T_max | 0.310 | 0.31 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 12; as_saved |
| llava | WD | LR | lefttoright | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 12; direction |
| llava | WT | 0.256 | 0.256 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 12; as_saved |
| qwen | ACL | 69.63 | 69.63 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 13; as_saved |
| qwen | ACR | 68.62 | 68.623 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 13; as_saved |
| qwen | RCI_mean | 0.108 | 0.108 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 13; as_saved |
| qwen | RCI_max | 0.173 | 0.173 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 13; as_saved |
| qwen | AT | 63.50 | 63.5 | [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | CSV record 18; as_saved |
| qwen | T_mean | 0.211 | 0.211 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 13; as_saved |
| qwen | T_max | 0.305 | 0.305 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 13; as_saved |
| qwen | WD | LR | lefttoright | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 13; direction |
| qwen | WT | 0.218 | 0.218 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 13; as_saved |

</details>

<details>
<summary>scienceqa — individual cell trace</summary>

| Model | Metric | Paper | Saved/derived | Source | Method |
|---|---|---:|---|---|---|
| chemvlm | ACL | 77.66 | 77.66 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 14; as_saved |
| chemvlm | ACR | 73.74 | 73.737 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 14; as_saved |
| chemvlm | RCI_mean | 0.114 | 0.114 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 14; as_saved |
| chemvlm | RCI_max | 0.220 | 0.22 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 14; as_saved |
| chemvlm | AT | 42.49 | 42.49 | [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | CSV record 2; as_saved |
| chemvlm | T_mean | 0.269 | 0.269 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 14; as_saved |
| chemvlm | T_max | 0.504 | 0.504 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 14; as_saved |
| chemvlm | WD | TD | topdown | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 14; direction |
| chemvlm | WT | 0.294 | 0.294 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 14; as_saved |
| claude | ACL | 58.51 | 58.511 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 15; as_saved |
| claude | ACR | 43.55 | 43.551 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 15; as_saved |
| claude | RCI_mean | 0.348 | 0.348 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 15; as_saved |
| claude | RCI_max | 0.522 | 0.522 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 15; as_saved |
| claude | AT | 68.68 | 68.68 | [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | CSV record 4; as_saved |
| claude | T_mean | 0.246 | 0.246 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 15; as_saved |
| claude | T_max | 0.384 | 0.384 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 15; as_saved |
| claude | WD | LR | lefttoright | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 15; direction |
| claude | WT | 0.282 | 0.282 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 15; as_saved |
| gpt | ACL | 85.11 | 85.106 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 16; as_saved |
| gpt | ACR | 80.25 | 80.253 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 16; as_saved |
| gpt | RCI_mean | 0.100 | 0.1 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 16; as_saved |
| gpt | RCI_max | 0.284 | 0.284 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 16; as_saved |
| gpt | AT | 69.95 | 69.95 | [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | CSV record 10; as_saved |
| gpt | T_mean | 0.242 | 0.242 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 16; as_saved |
| gpt | T_max | 0.402 | 0.402 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 16; as_saved |
| gpt | WD | RL | righttoleft | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 16; direction |
| gpt | WT | 0.306 | 0.306 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 16; as_saved |
| gemini | ACL | 58.00 | 58.0 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 17; as_saved |
| gemini | ACR | 53.50 | 53.5 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 17; as_saved |
| gemini | RCI_mean | 0.195 | 0.195 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 17; as_saved |
| gemini | RCI_max | 0.307 | 0.307 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 17; as_saved |
| gemini | AT | 18.38 | 18.38 | [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | CSV record 7; as_saved |
| gemini | T_mean | 0.427 | 0.427 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 17; as_saved |
| gemini | T_max | 0.745 | 0.745 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 17; as_saved |
| gemini | WD | RL | righttoleft | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 17; direction |
| gemini | WT | 0.526 | 0.526 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 17; as_saved |
| internvl | ACL | 85.11 | 85.106 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 18; as_saved |
| internvl | ACR | 84.04 | 84.043 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 18; as_saved |
| internvl | RCI_mean | 0.065 | 0.065 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 18; as_saved |
| internvl | RCI_max | 0.128 | 0.128 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 18; as_saved |
| internvl | AT | 42.75 | 42.75 | [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | CSV record 14; as_saved |
| internvl | T_mean | 0.373 | 0.373 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 18; as_saved |
| internvl | T_max | 0.550 | 0.55 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 18; as_saved |
| internvl | WD | RL | righttoleft | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 18; direction |
| internvl | WT | 0.473 | 0.473 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 18; as_saved |
| llava | ACL | 39.36 | 39.362 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 19; as_saved |
| llava | ACR | 39.36 | 39.362 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 19; as_saved |
| llava | RCI_mean | 0.182 | 0.182 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 19; as_saved |
| llava | RCI_max | 0.182 | 0.182 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 19; as_saved |
| llava | AT | 46.88 | 46.88 | [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | CSV record 17; as_saved |
| llava | T_mean | 0.259 | 0.259 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 19; as_saved |
| llava | T_max | 0.356 | 0.356 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 19; as_saved |
| llava | WD | RL | righttoleft | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 19; direction |
| llava | WT | 0.276 | 0.276 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 19; as_saved |
| qwen | ACL | 87.23 | 87.234 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 20; as_saved |
| qwen | ACR | 84.18 | 84.176 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 20; as_saved |
| qwen | RCI_mean | 0.073 | 0.073 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 20; as_saved |
| qwen | RCI_max | 0.120 | 0.12 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 20; as_saved |
| qwen | AT | 71.28 | 71.28 | [A](outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv) | CSV record 20; as_saved |
| qwen | T_mean | 0.227 | 0.227 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 20; as_saved |
| qwen | T_max | 0.412 | 0.412 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 20; as_saved |
| qwen | WD | RL | righttoleft | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 20; direction |
| qwen | WT | 0.269 | 0.269 | [M](outputs/advanced_metrics/table4_master_summary.csv) | CSV record 20; as_saved |

</details>

## 6. Computation lineage and script locations

Start with the raw outputs, then trace the relevant summary scripts. The following is a dependency reconstruction from code references and saved arithmetic, not a verified execution log.

```mermaid
flowchart TD
    C[outputs/perturb_scaling] --> S[summarize_perturb_scaling.py]
    S --> CC[perturb_scaling_compact.csv]
    CC --> R[compute_full_rci2.py]
    R --> RS[full_rci_summary.csv / model_dataset_summary]
    D[outputs/spatial_reasoning_diagnostics] --> T[analyze_spatial_traversal.py]
    T --> TS[spatial_traversal_rci.csv]
    TS --> P[plot_pareto_traversal_robustness_map.py]
    RS --> M[build_table4_summary.py]
    CC --> M
    TS --> M
    E[robustness_entropy_summary.csv] --> M
    M --> F[Manuscript Table 1]
    P --> F
    G[Supplementary MathVista CSVs] --> F
```

### Script reference index

| Script | Line in recovered snapshot | Referenced artifact | Audit operation |
|---|---:|---|---|
| [analyze_spatial_traversal.py](scripts/analysis/analyze_spatial_traversal.py#L400) | 400 | spatial_traversal_rci | write candidate |
| [analyze_spatial_traversal_weight_sensitivity.py](scripts/analysis/analyze_spatial_traversal_weight_sensitivity.py#L414) | 414 | spatial_traversal_rci | write candidate |
| [build_table4_summary.py](scripts/analysis/build_table4_summary.py#L8) | 8 | table4_master_summary | write candidate |
| [build_table4_summary.py](scripts/analysis/build_table4_summary.py#L40) | 40 | perturb_scaling_compact | read candidate |
| [build_table4_summary.py](scripts/analysis/build_table4_summary.py#L41) | 41 | full_rci_model_dataset_summary | read candidate |
| [build_table4_summary.py](scripts/analysis/build_table4_summary.py#L42) | 42 | robustness_entropy_summary | read candidate |
| [build_table4_summary.py](scripts/analysis/build_table4_summary.py#L43) | 43 | spatial_traversal_rci | read candidate |
| [compute_full_rci.py](scripts/analysis/compute_full_rci.py#L6) | 6 | full_rci_summary | write candidate |
| [compute_full_rci.py](scripts/analysis/compute_full_rci.py#L52) | 52 | robustness_entropy_summary | reference |
| [compute_full_rci.py](scripts/analysis/compute_full_rci.py#L212) | 212 | full_rci_model_dataset_summary | write candidate |
| [compute_full_rci2.py](scripts/analysis/compute_full_rci2.py#L6) | 6 | perturb_scaling_compact | reference |
| [compute_full_rci2.py](scripts/analysis/compute_full_rci2.py#L8) | 8 | full_rci_summary | reference |
| [compute_full_rci2.py](scripts/analysis/compute_full_rci2.py#L9) | 9 | full_rci_model_dataset_summary | reference |
| [compute_robustness_entropy.py](scripts/analysis/compute_robustness_entropy.py#L8) | 8 | robustness_entropy_summary | write candidate |
| [gemini_weight_sensitivity.py](scripts/analysis/gemini_weight_sensitivity.py#L5) | 5 | spatial_traversal_rci | reference |
| [gemini_weight_sensitivity.py](scripts/analysis/gemini_weight_sensitivity.py#L12) | 12 | spatial_traversal_rci | reference |
| [plot_fragility_curves.py](scripts/analysis/plot_fragility_curves.py#L8) | 8 | perturb_scaling_compact | reference |
| [plot_pareto_robustness_map.py](scripts/analysis/plot_pareto_robustness_map.py#L6) | 6 | table4_master_summary | reference |
| [plot_pareto_traversal_robustness_map.py](scripts/analysis/plot_pareto_traversal_robustness_map.py#L8) | 8 | spatial_traversal_rci | reference |
| [plot_pareto_traversal_robustness_map.py](scripts/analysis/plot_pareto_traversal_robustness_map.py#L14) | 14 | pareto_traversal_robustness_map_values | reference |
| [summarize_perturb_scaling.py](scripts/analysis/summarize_perturb_scaling.py#L43) | 43 | perturb_scaling_compact | write candidate |

`build_table4_summary.py` reads the compact accuracy, model/dataset RCI, entropy, and spatial RCI summaries (lines 40–43). The two full RCI scripts reference the same output names; do not rerun them in place. The saved RCI weights identify `compute_full_rci2.py` as the matching implementation, not proof of its historical invocation.

## 7. Exceptions and methodological caveats

- GPT-4.1 MathVista: [G](outputs/advanced_metrics/spatial_traversal/gpt41_mathvista_manual_trci.csv) gives A_T 59.6875, T_mu approximately 0.196464, T_max 0.304251, W_D RL, W_T 0.201100. The published T_mu 0.194 is present in [P](outputs/advanced_metrics/figures/pareto_traversal_robustness_map_values.csv), not reproduced by the 16-state manual CSV mean. Do not silently reconcile the difference.
- InternVL MathVista: [I](outputs/advanced_metrics/spatial_traversal/internvl_mathvista_manual_trci.csv) yields A_T 34.4375, T_mu 0.5377765661, T_max 0.6315595514, W_D RL, W_T 0.5468617232. All five round to the manuscript. Verify the underlying cohort (older 200-question files also exist).
- Recovered RCI uses 0.70 clipped relative accuracy drop + 0.30 error rate; zero clean accuracy is substituted with zero drop. All 320 saved RCI condition rows use weights 0.7, 0, 0, 0.3. This differs from the manuscript definition.
- Recovered traversal score uses 0.40 accuracy drop + 0.20 entropy component + 0.25 error rate + 0.15 severity. Its 340 saved rows match that arithmetic. The error rate is not the category-weighted conditional failure term described in the paper.
- Claude MMJEE: 46 corruption-clean records, zero marked correct, many invalid/unknown parsed answers. The spatial clean baseline differs (4/46). Investigate raw answers and parser before interpreting the result. Recorded API identifier `anthropic/claude-opus-4` does not establish Opus 4.7.
- ChemVLM MMJEE: 7/46 clean correct, higher mean corrupted accuracy; negative relative drops are clipped in historical implementation.
- Candidate cohort sizes: 46 MMJEE, 94 ScienceQA, 540 MathVista; Gemini has 50 on ScienceQA and MathVista, and older InternVL cohorts differ. Confirm question identity and exact scope.
- Hardcoded/manual aggregates and scripts modified in place can reflect legitimate historical workflows. They require traceable derivation, not assumptions of fabrication. Preserve them unchanged.

## 8. Quick inspection commands

```bash
cd /scratch/sr7849/vlm_chem_eval
git status
git show -s --oneline bc5aa40
cat outputs/advanced_metrics/table4_master_summary.csv
head -n 5 outputs/advanced_metrics/full_rci_summary.csv
head -n 5 outputs/advanced_metrics/spatial_traversal/spatial_traversal_rci.csv
cat outputs/advanced_metrics/figures/pareto_traversal_robustness_map_values.csv
diff -u scripts/analysis/compute_full_rci.py scripts/analysis/compute_full_rci2.py
grep -RnE "full_rci_summary|spatial_traversal_rci|table4_master_summary|manual_trci" scripts --include="*.py"
```

To rerun the read-only trace (if the external audit script is still installed):

```bash
cd /scratch/sr7849
bash bruce_table_trace.sh
```

Reports: `/scratch/sr7849/BRUCE_table_trace/` and `/scratch/sr7849/BRUCE_table_trace_reports.tar.gz`. `cell_matches.tsv` lists all comparisons (including mismatches); `best_sources.tsv` lists matching candidates; `script_references.tsv` lists references; `numeric_literal_hits.tsv` lists potential literal matches.

## 9. Preserve the original and separate revisions

Keep historical CSVs and scripts in place. Use a new `revision/` directory for reconstructed tables, corrected parsing, new metrics, uncertainty and taxonomy validation. Do not overwrite outputs by executing historic scripts until their output paths are isolated.

---

## Appendix: broader BRUCE evidence and reviewer investigation guide

Historical snapshot: bc5aa40ca1938e5f554491835115480e11fbb4e8. Root: `/scratch/sr7849/vlm_chem_eval`. Based on deep audit bundle 20261130_201700_449000. Preserve original files; all revision outputs should be separate. Source line references refer to recovered source snapshots, not a verified historical execution trace.

## Priority evidence registry
| ID | Path relative to root | Role / finding | Status |
|---|---|---|---|
| A01 | scripts/analysis/compute_full_rci2.py | 0.70 accuracy drop + 0.30 error rate; clips negative drop, substitutes zero for zero baseline | Matches saved component weights |
| A01 | scripts/analysis/compute_full_rci.py | Earlier four-component candidate; zero baseline becomes NaN, failure weights lines 15–30 | Alternative, not saved RCI configuration |
| A01 | scripts/analysis/compute_rci.py | Earlier metric implementation | Alternative |
| A01 | outputs/advanced_metrics/full_rci_summary.csv | 320 rows; all weights 0.7,0,0,0.3 | Verified saved configuration |
| A01 | outputs/advanced_metrics/full_rci_model_dataset_summary.csv | Model/dataset aggregates | Preserve |
| A02 | scripts/analysis/analyze_spatial_traversal.py | Lines 330–400: 0.4 accuracy, 0.2 entropy, 0.25 error rate, 0.15 severity | Verified arithmetic against 340 saved rows |
| A02 | outputs/advanced_metrics/spatial_traversal/spatial_traversal_rci.csv | Component-level T-RCI | Verified arithmetic |
| A03 | outputs/perturb_scaling/claude_opus47_mmjee_clean.csv | 46 rows, 0 correct; 27 I, 9 UNKNOWN, 4 AI, 3 A, 2 D, 1 DI | Raw response review needed |
| A03 | scripts/analysis/run_claude_perturb_scaling.py | Lines 84–123 answer parser; model ID line 28 anthropic/claude-opus-4 | Parser and identity audit |
| A03 | scripts/analysis/run_claude_spatial_traversal.py | Separate spatial protocol; zero severity 4/46 correct | Compare prompts/parser |
| A04 | outputs/perturb_scaling/chemvlm8b_mmjee_clean.csv | 7/46 correct, versus 13/46 at crop_0p05; spatial baseline 3/46 | Verify matched IDs and scoring |
| A05 | outputs/advanced_metrics/spatial_traversal/spatial_traversal_all_rows.csv | 53,733 records, 28,232 incorrect, 25,501 correct; source_file and inferred label fields | Preserve; deduplicate by provenance before analysis |
| A05 | outputs/advanced_metrics/spatial_traversal/spatial_failure_taxonomy_counts.csv | 1,183 aggregate rows, sum 28,232 | Verified aggregate total |
| A05 | scripts/analysis/analyze_spatial_traversal.py | Lines 109–134 keyword classifier, existing labels take precedence | Reconstruct and validate |
| A05 | scripts/analysis/plot_global_failure_taxonomy_heatmap.py | Lines 18–54 map broad labels, visual maps to OCR first | Revise taxonomy mapping |
| A05 | outputs/advanced_metrics/spatial_traversal/figures/global_failure_taxonomy_heatmap_values.csv | Seven-model heatmap values | Inspect actual inclusion scope |
| A05 | scripts/analysis/plot_failure_taxonomy_fine_bars.py | Lines 13–55 coarse totals and manually refined subtype counts | Historical artifact, provenance unresolved |
| A05 | scripts/analysis/plot_failure_taxonomy_stacked_bars.py | Alternative plot | Compare |
| A05 | outputs/advanced_metrics/spatial_traversal/figures/fine-taxonomy/ | Four count versions: 22,649 twice; 26,134 twice; distinct distributions | Preserve all; reconstruct from raw data |
| A06 | outputs/spatial_reasoning_diagnostics/qwen25vl72b_* | 13,600 raw outputs, no nonempty reasoning fields; 5,068 errors all other | Inspect raw responses; distinguish unclassifiable |
| A07 | outputs/perturb_scaling/ | 17 typical conditions; 46 MMJEE, 94 ScienceQA, 540 MathVista; Gemini 50 on latter two | Verify final cohorts and cross-model intersections |
| A07 | outputs/spatial_reasoning_diagnostics/ | 20 typical states; separate clean predictions, some missing baselines | Verify pairing and repeated baselines |
| A08 | scripts/analysis/run_*_perturb_scaling.py; run_*_spatial_traversal.py; sbatch/ | Prompts, API/checkpoint identities, generation settings | Inspect actual job provenance |
| A08 | scripts/analysis/compute_calibration.py; outputs/advanced_metrics/*calibration* | Calibration records and binning code | Verify settings and coverage |
| A09 | scripts/analysis/analyze_spatial_traversal_weight_sensitivity.py | Five weighting configurations, output spatial_traversal_rci_weight_sensitivity.csv | Full output not recovered in bundle |
| A09 | scripts/analysis/gemini_weight_sensitivity.py; outputs/advanced_metrics/spatial_traversal/gemini_weight_sensitivity.csv | 60 rows, Gemini only | Cannot substantiate all-model ranking claim |
| A10 | scripts/analysis/build_table4_summary.py | Inputs compact perturbation, RCI model summary, entropy summary, spatial RCI; excludes severity zero for T-RCI | Candidate Table 1 lineage |
| A10 | outputs/advanced_metrics/table4_master_summary.csv | 20 rows; matches disputed MMJEE values; missing three MathVista T-RCI entries | Compare final manuscript |
| A10 | outputs/advanced_metrics/spatial_traversal/gpt41_mathvista_manual_trci.csv | 16 rows; mean 0.196463, not published 0.194 | Reconstruct |
| A10 | outputs/advanced_metrics/spatial_traversal/internvl_mathvista_manual_trci.csv | 16 rows; mean 0.537777; older cohort candidate | Reconstruct |
| A11 | outputs/advanced_metrics/spatial_traversal/spatial_traversal_all_rows.csv | Candidate question trajectories | Test behavioral prediction vs severity only |
| A12 | scripts/spatial/spatial_crop_ops.py; scripts/analysis/perturb_scaling_utils.py | Crop and perturbation operations | Verify exact parameters; new answerability control likely needed |
| A13 | outputs/perturb_scaling/; outputs/spatial_reasoning_diagnostics/ | Paired IDs/ground truth | Bootstrap by original question, not condition row |
| A14 | scripts/analysis/compute_full_rci2.py; example_crop_images2.py; scripts/analysis/spatial_crop_ops.py | Version candidates; last is empty | No deletion before provenance verification |

## Key decisions
- Reparse Claude raw responses with strict explicit answer extraction; never select answers using ground truth. Report unparseable/refusal/API error separately. Original parser filters by valid_letters; investigate why I is allowed before attributing errors to pronoun extraction.
- Recorded Claude API identifier is anthropic/claude-opus-4, not proof of 4.7. Qwen recorded identifier supports 72B.
- Use a signed absolute accuracy change and report undefined relative change when clean accuracy is zero; consider common-component metric only after validating components. Do not silently rewrite historical scores.
- Reconstruct failure counts from eligible unique records with explicit scope; automated total 28,232 includes 4,146 severity-zero errors and 223 Grok errors. Manual 26,134 total not yet reconciled. Earlier 26,134 table differs from manual category totals.
- Use question-level paired bootstrap, report subset sizes by model and protocol, verify question identity beyond ID/ground-truth hashes. Do not infer repeated API calls from identical clean distributions.
- Validate taxonomy with independent annotation; missing evidence is unclassifiable, not a reasoning error. Test answerability-preserving controls separately.
- Preserve all old versions and use a registry rather than moving files with hardcoded paths. Original archive logs not inspected; selectively recover them if needed.

## Audit bundle navigation
`evaluation_registry.tsv`, `cohort_summary.tsv`, `pairing_details.tsv` establish candidate coverage; `mmjee_clean_summary.tsv`, `mmjee_clean_diagnostics.tsv` flag parsing anomalies; `taxonomy_checks.txt` and `table__*` establish saved aggregate counts; `source__*` and `diff__*` expose implementation differences. Bundle excludes full raw response text and complete row-level records, so corrected metrics and final counts cannot yet be computed from it alone.

