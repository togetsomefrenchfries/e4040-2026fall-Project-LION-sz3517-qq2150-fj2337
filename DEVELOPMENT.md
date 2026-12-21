# Team LION development history

This archive describes the early compact CIFAR-10 project. The [team log](README.md#four-week-work-log) records reported work periods. The course branch also incorporates [a separate development history](https://github.com/ecbme4040/e4040-2026fall-e4040-2026fall-project-group-35/commit/e9ef5dea5b5dbd36da3db4c1cf186ca36fb86ddc) with author dates starting December 2. Author dates, model save times and the date of import into the course repository measure different events. See the [B0 index](results/tensorflow_b0/README.md) for the later TensorFlow models.

The team recalls working intermittently from around November 30 through December 18, 2026. The earliest saved model in this project dates to December 15. The first commit on the original main branch is dated December 16. Later records cover the second set of ablations and the final report.

## Original Git history

All five commits in the [downloaded revision](https://github.com/Cyan-Qin/e4040-2026fall-Project-LION-sz3517-qq2150-fj2337/tree/e48d0b601fbd9d9b2f0d168921da0c9ebc764bfa) list `Cyan-Qin` as author. The [team contribution table](README.md#team-contributions) describes how the members divided the work. Times below use the UTC−05:00 offset recorded by Git in December 2026.

| Authored | Committed | Commit | Changes |
| --- | --- | --- | --- |
| Dec 16, 22:20 | Dec 16, 22:20 | [`e032c73`](https://github.com/Cyan-Qin/e4040-2026fall-Project-LION-sz3517-qq2150-fj2337/commit/e032c732e7c5b87dbed648eb81219b73fcf15da8) | Added the CIFAR-10 split, training scripts, baseline and RepVGG runs, fusion checks, seed-42 ablations, and benchmarks. |
| Dec 16, 22:22 | Dec 16, 22:22 | [`695ebac`](https://github.com/Cyan-Qin/e4040-2026fall-Project-LION-sz3517-qq2150-fj2337/commit/695ebac91753fee829657565f839f458f401650d) | Updated the team introduction in the README. |
| Dec 19, 22:46 | Dec 20, 00:04 | [`8691f37`](https://github.com/Cyan-Qin/e4040-2026fall-Project-LION-sz3517-qq2150-fj2337/commit/8691f37e317d44bf459e1da190686f623abb1d06) | Added the seed-123 ablation scripts, checkpoints, training logs, and test results. |
| Dec 20, 02:29 | Dec 20, 02:29 | [`daaee1a`](https://github.com/Cyan-Qin/e4040-2026fall-Project-LION-sz3517-qq2150-fj2337/commit/daaee1ad1dc5299803b118c84ba152312f4aa3bb) | Added the final report and revised the notebook and reproduction instructions. |
| Dec 20, 02:33 | Dec 20, 02:33 | [`e48d0b6`](https://github.com/Cyan-Qin/e4040-2026fall-Project-LION-sz3517-qq2150-fj2337/commit/e48d0b601fbd9d9b2f0d168921da0c9ebc764bfa) | Edited the README after the report update. |

## Model checkpoints

Each save time comes from the `date_saved` field in `metadata.json` inside the linked run's Keras file. Keras records no time zone here. These times identify model saves and do not establish when individual lines of code were written.

| Saved | Run | Seed | Validation record |
| --- | --- | --- | --- |
| 2026-12-15 23:42:10 | [Baseline CNN](results/baseline_symmetric/) | 42 | [Epoch 48, 90.34% validation accuracy](results/baseline_symmetric/summary.json) |
| 2026-12-16 00:59:23 | [RepVGG](results/repvgg/) | 42 | [Epoch 45, 89.52% validation accuracy](results/repvgg/summary.json) |
| 2026-12-16 01:09:17 | [Fused RepVGG](results/repvgg_fusion/) | 42 | [5,000 of 5,000 validation predictions matched](results/repvgg_fusion/validation_equivalence.json) |
| 2026-12-16 02:18:38 | [Baseline CNN](results/baseline_seed123/) | 123 | [Epoch 50, 90.20% validation accuracy](results/baseline_seed123/summary.json) |
| 2026-12-16 03:28:03 | [RepVGG](results/repvgg_seed123/) | 123 | [Epoch 42, 89.18% validation accuracy](results/repvgg_seed123/summary.json) |
| 2026-12-16 04:30:48 | [Without 1×1 branch](results/ablation_no_1x1_seed42/) | 42 | [Epoch 46, 89.94% validation accuracy](results/ablation_no_1x1_seed42/summary.json) |
| 2026-12-16 05:55:57 | [Without identity branch](results/ablation_no_identity_seed42/) | 42 | [Epoch 47, 89.64% validation accuracy](results/ablation_no_identity_seed42/summary.json) |
| 2026-12-19 19:29:27 | [Without 1×1 branch](results/ablation_no_1x1_seed123/) | 123 | [Epoch 42, 89.46% validation accuracy](results/ablation_no_1x1_seed123/summary.json) |
| 2026-12-19 22:20:18 | [Without identity branch](results/ablation_no_identity_seed123/) | 123 | [Epoch 50, 90.32% validation accuracy](results/ablation_no_identity_seed123/summary.json) |

The eight training runs use `best_model.keras`. The conversion uses `fused_model.keras` and the seed-42 RepVGG weights. The validation links lead to the saved run summaries and the fusion comparison.
