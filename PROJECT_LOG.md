# COMP8851 Group 2 - Project Task and Contribution Log

## Purpose

This record documents agreed responsibilities, deadlines, progress, outcomes, and supporting evidence for the COMP8851 Major Project. It should be updated throughout the semester using factual and objective information.

The historical contribution summary below is carried forward from the **Individual Contributions** section of Assessment 1. It is included as background only and is not intended to reconstruct weekly records from before this log was established.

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
| 31 August 2026 | Prepare the initial baseline forecasting workflow and identify the required processed-data columns | Sri Manju Baargavi Rangaraj Ganesh | 7 September 2026 | The baseline pipeline is now completed and uses the canonical trailing-7 definition; this status does not assign ownership of later corrections | `baseline_models/run_baselines.py`; `baseline_models/outputs/` |
| 31 August 2026 | Begin preparing sentiment features and continue reviewing literature relevant to sentiment-based forecasting | Naaz Rashid Shaikh | 7 September 2026 | The sentiment feature is now available in the project; implementation ownership remains subject to contribution evidence | Configuration B and D arrays under `project_pipeline/output/windows/` |
| 31 August 2026 | Review the SURGE reply/repost information and begin identifying suitable interaction features | Shubhi Shrivastava | 7 September 2026 | The interaction-edge-to-post ratio is now available in the project; implementation ownership remains subject to contribution evidence | Interaction feature in Configurations C and D |

## Current Technical Milestones

| Milestone | Current outcome | Evidence |
|---|---|---|
| Dataset scope | Current expanded SURGE release; 62 matched events at the 1D core granularity | `project_pipeline/output/event_summary.csv` |
| Target and windows | DI is the number of posts per daily bin; 14-day lookback to a 7-day DI forecast | `project_pipeline/build_windows.py` |
| Controlled configurations | A: DI; B: DI + sentiment; C: DI + interaction ratio; D: all three | `project_pipeline/output/windows/` |
| Canonical baselines | Last Value and trailing-7 Moving Average | `baseline_models/run_baselines.py` |
| Main model | Fixed PatchTSMixer backbone across A/B/C/D and seeds 42–46 | `forecasting_model/`; `results/patchtsmixer_*` |
| Causal sensitivity | Supplementary evaluation using causal historical inputs and existing trained checkpoints; no retraining | `project_pipeline/build_1d_dataset_causal.py`; `forecasting_model/evaluate_causal_sensitivity.py` |
| Final evaluation | Pooled, horizon, event/category, bootstrap, Gemini-excluded, baseline, and causal-sensitivity tables generated | `results/final_evaluation/` |

## Meeting Record

| Meeting date | Attendees | Key decisions or outcomes | Tasks confirmed for the next meeting |
|---|---|---|---|
| 31 August 2026 |Sri, Akshay, Naaz and Shubhi | Reviewed the Assessment 1 feedback and confirmed that the group will maintain a shared GitHub repository and contribution record. Confirmed SURGE as the main dataset, future Discussion Intensity as the prediction target, and sentiment and interaction information as supporting signals. | Akshay: continue project coordination and begin data preprocessing.<br>Sri: prepare the baseline forecasting workflow.<br>Naaz: begin sentiment feature preparation and continue the literature review.<br>Shubhi: begin reviewing and constructing interaction features.<br>All members: upload relevant code and outputs to GitHub and update the contribution record. |
| 7 September 2026 | Meeting details not recorded in this repository | Technical repository state updated through the current preprocessing, baseline, PatchTSMixer, causal-sensitivity, and evaluation artifacts. This row does not assign unverified individual contributions. | Team to confirm contribution evidence and assessment-facing wording before submission. |

## Contribution-record note

Technical completion in this log is supported by repository artifacts. Individual authorship or contribution claims should be confirmed by the team using commits, pull requests, meeting notes, or other direct evidence before assessment submission.
