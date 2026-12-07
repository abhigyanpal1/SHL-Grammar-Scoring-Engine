# Spoken Audio Grammar Scoring — SHL Hiring Assessment 2026

Abhigyan Pal | Research AI Engineer hiring assessment

## Results and scope
The archived experiment state dated 24 October 2026 records public leaderboard rank P1 and displayed RMSE 0.2900. The previous day's baseline scored 0.2929. These are historical public leaderboard results, not independent held-out test estimates. Scales 3.40 and 3.70 tied at displayed precision; their exact ordering is unknown.

This repository is a post-competition reconstruction of the **final prediction refinement stage**, not the original Kaggle notebooks or a complete audio-to-score training implementation. Original upstream training code is currently unavailable. The final stage was verified against the original submitted CSV: all 216 predictions match within 1e-12 (maximum observed absolute difference 8.88e-16). The original submission is retained separately for the assessment.

## Methodology
Archived experiments explored audio and text models, including Whisper, WavLM, HuBERT, Wav2Vec2 and text-based regression/ordinal models. The baseline was subsequently calibrated using historical public leaderboard feedback. The final recorded improvement used nonlinear WavLM KNN residual transfer. The archive records K=45, score penalty=0.35, temperature=0.20, base shrinkage=0.20, confidence quantile=0.80 and global mask. The selected configuration's recorded mean validation gain across 15 seeds was 0.00062175, with positive gains in all seeds. These validation statistics are archived results and have not been independently rerun.

The final stage scales the difference between baseline predictions and an archived WavLM-refined candidate at scale 0.25:

`prediction = baseline + (scale / 0.25) * (candidate_025 - baseline)`

The submitted scale was 3.70. Scale selection and the earlier geometric calibration used repeated public leaderboard feedback, which introduces risk of public-split overfitting. No claim of private leaderboard performance or competition-rule compliance is made here. The upstream KNN and baseline model training are not implemented in this reconstruction.

## Reproduce the final stage
Python 3.10+ recommended. Install dependencies:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

From your authorized local backups, extract the following two files into `artifacts/`:

- `SUBMIT_GEOMETRY_ABSOLUTE_FINAL_ROBUST_OPT.csv` — October 23 archive, `champions/`
- `LIVE_WAVLM_GLOBAL_S025_ROW_AUDIT.csv` — October 24 archive, `audits/`

Run:

```bash
python reproduce.py
```

To compare with the original submission (place it in `artifacts/` first):

```bash
python reproduce.py --reference artifacts/SUBMIT_FINAL_TODAY_WAVLM_S370_ON_0p2900.csv
```

The reconstructed result is saved to `outputs/abhigyan_pal.csv`. For the application upload, use the original submitted CSV, not the regenerated file.

## Data availability
Competition data, row-level predictions, embeddings, audit files and backups are deliberately excluded from the public repository. Access requires the original authorized artifacts. Confirm SHL's sharing rules before publishing even derived artifacts or assessment-specific code. The included tests use synthetic data only.
