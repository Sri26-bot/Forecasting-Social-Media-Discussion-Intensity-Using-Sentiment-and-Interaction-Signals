# COMP8851 Group - Project Task and Contribution Log

## Purpose

This record documents agreed responsibilities, deadlines, progress, outcomes, and supporting evidence for the COMP8851 Major Project. It should be updated throughout the semester using factual and objective information.

The historical contribution summary below is carried forward from the **Individual Contributions** section of Assessment 1. It is included as background only and is not intended to reconstruct weekly records from before this log was established.

**Status as of 2 November 2026:** Core SURGE forecasting experiments and supplementary evaluations have been completed. Final reporting and presentation preparation remain. This is a technical project status, not a verified statement about individual authorship.

## Status options

- Not started
- In progress
- Ready for review
- Completed
- Delayed
- Blocked

## Historical contribution summary from Assessment 1

| Member | Contributions recorded in Assessment 1 |
|---|---|
| Akshay Kumar Ramesh Kumar | Project coordination and stewardship; research gap identification; dataset exploration; methodology planning. |
| Sri Manju Baargavi Rangaraj Ganesh | Research question refinement; experimental design; Overleaf setup. |
| Naaz Rashid Shaikh | Literature review; sourcing reference papers; report structuring. |
| Shubhi Shrivastava | Dataset review; reference checking; initiation report preparation. |

## Current Task Record

| Date agreed | Assigned responsibility | Assigned member(s) | Agreed deadline | Current project status or outcome | Evidence or completed-work link |
|---|---|---|---|---|---|
| 31 August 2026 | Create the shared GitHub repository and establish the project contribution record | Sri Manju Baargavi Rangaraj Ganesh | 31 August 2026 | Completed | [GitHub repository](https://github.com/Sri26-bot/COMP8851-Major-Project) |
| 31 August 2026 | Begin preparing and preprocessing the SURGE data and document the preprocessing steps | Akshay Kumar Ramesh Kumar | 7 September 2026 | Completed and available for review | `project_pipeline/build_1d_dataset.py`; 62 matched events and 4,081 event-day rows |
| 31 August 2026 | Prepare the initial baseline forecasting workflow and identify the required processed-data columns | Sri Manju Baargavi Rangaraj Ganesh | 7 September 2026 | Baseline pipeline completed and uses the canonical trailing-7 definition; this status does not assign ownership of later corrections | `baseline_models/run_baselines.py`; `baseline_models/outputs/` |
| 31 August 2026 | Begin preparing sentiment features and continue reviewing literature relevant to sentiment-based forecasting | Naaz Rashid Shaikh | 7 September 2026 | Sentiment feature available; implementation ownership remains subject to contribution evidence | Configuration B and D arrays under `project_pipeline/output/windows/` |
| 31 August 2026 | Review the SURGE reply/repost information and begin identifying suitable interaction features | Shubhi Shrivastava | 7 September 2026 | Interaction-edge-to-post ratio available; implementation ownership remains subject to contribution evidence | Configurations C and D |

### Additional completed work

These entries document completed project deliverables; they are **not** retrospective claims that particular tasks were assigned to specific members on particular dates.

| Workstream | Status | Outcome | Evidence |
|---|---|---|---|
| Forecasting-window validation | Completed | Chronological event-contained windows; 1,634 training, 184 validation and 510 test windows per configuration | `project_pipeline/build_windows.py`; `project_pipeline/output/windows/` |
| Baseline comparison | Completed | Last Value and Trailing-7 Moving Average evaluated on validation and test data | `baseline_models/run_baselines.py`; `baseline_models/outputs/` |
| PatchTSMixer training | Completed | Configurations A/B/C/D evaluated using seeds 42–46, with validation-based checkpoint selection | `forecasting_model/`; `results/patchtsmixer_*` |
| Extended evaluation | Completed | Forecast-horizon, event-level, category-level, and pooled comparisons | `forecasting_model/evaluate_results.py`; `results/final_evaluation/` |
| Statistical uncertainty | Completed | Paired event-level MAE differences with 10,000 bootstrap resamples and 95% percentile intervals | `results/final_evaluation/` |
| Extreme-event analysis | Completed | Supplementary Gemini-excluded results reported alongside the full official test results | `results/final_evaluation/` |
| Imputation sensitivity | Completed | Forward-only historical-input sensitivity evaluated using existing checkpoints, without retraining | `project_pipeline/build_1d_dataset_causal.py`; `forecasting_model/evaluate_causal_sensitivity.py` |
| Supervisor progress update | Completed | Seven-page progress report dated 24 October 2026, summarising methods, results, limitations and future work | `COMP8851_Major_Project(7).pdf` (submitted report; not necessarily a repository file) |

## Current Technical Milestones

| Milestone | Current outcome | Evidence |
|---|---|---|
| Dataset scope | Expanded SURGE release; 62 matched events at the 1D core granularity, 4,081 event-day records | `project_pipeline/output/event_summary.csv` |
| Target and windows | DI is the number of posts per daily bin; 14-day lookback to a 7-day DI forecast | `project_pipeline/build_windows.py` |
| Controlled configurations | A: DI; B: DI + sentiment; C: DI + interaction ratio; D: all three | `project_pipeline/output/windows/` |
| Canonical baselines | Last Value and Trailing-7 Moving Average | `baseline_models/run_baselines.py` |
| Main model | Fixed PatchTSMixer backbone across A/B/C/D and seeds 42–46 | `forecasting_model/`; `results/patchtsmixer_*` |
| Extended evaluation | Pooled, horizon-wise, event-level and category-level performance analyses | `forecasting_model/evaluate_results.py`; `results/final_evaluation/` |
| Bootstrap analysis | Paired event resampling; 10,000 resamples, 95% percentile intervals; exploratory, not adjusted for multiple comparisons | `results/final_evaluation/` |
| Extreme-event influence | Gemini 2.5 release retained in official results; event-excluded sensitivity reported separately | `results/final_evaluation/` |
| Forward-only sensitivity | Supplementary evaluation using forward-only historical inputs and existing trained checkpoints; no causal retraining | `project_pipeline/build_1d_dataset_causal.py`; `forecasting_model/evaluate_causal_sensitivity.py` |
| Final evaluation | Summary tables generated for all reported analyses | `results/final_evaluation/` |
| Final reporting | In progress | Supervisor progress report dated 24 October 2026; final report and presentation pending |

## Summary of Research Findings

- **Pooled test MAE:** Last Value was the strongest evaluated method (0.930488).
- **Pooled test MSE:** PatchTSMixer configuration D had the lowest reported MSE (193.829028).
- **PatchTSMixer configurations:** B had the lowest pooled MAE among the four configurations (0.982858); differences between configurations were small.
- **Event-weighted MAE:** Bootstrap intervals for A–B and A–C were above zero, suggesting modest average event-level improvements from sentiment or interaction separately. A–D and B–C intervals included zero.
- **Interpretation:** Neither sentiment nor interaction consistently dominated across evaluation perspectives. The Gemini extreme event strongly influenced pooled MSE.
- **Limitation:** The forward-only sensitivity check did not retrain models under a fully causal preprocessing pipeline.

## Remaining Project Tasks (assign owners and deadlines with the team)

| Task | Status | Assigned member(s) | Deadline |
|---|---|---|---|
| Consolidate final results, figures and research-question interpretation | In progress | Shubi and Naaz | 4 Nov 2026 |
| Finalise limitations, external-dataset future-work discussion and conclusions | In progress | Akshay and Sri | 4 Nov 2026 |
| Prepare final research report and presentation | In progress | Sri and Akshay | 6 Nov 2026 |
| Verify reproduction instructions and required generated artifacts | Completed | Sri | 2 Nov 2026 |
| Confirm individual contributions against commits, pull requests and meeting notes | Ready for review | All team members to confirm | 7 Nov 2026 |

## Contribution-record note

Technical completion in this log is supported by project artifacts and the submitted progress report. Individual authorship or contribution claims should be confirmed by the team using commits, pull requests, meeting notes, or other direct evidence before assessment submission. Missing meeting details must not be reconstructed as facts.
