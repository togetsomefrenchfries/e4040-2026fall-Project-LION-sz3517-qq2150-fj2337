# Team LION contributions by file

Team members shared their work with Qing Qin over WeChat. Qing assembled the files in the team repository. The links below follow the division of work in [Table X](E4040.2026Fall.LION.report.fj2337.qq2150.sz3517.pdf#page=8). The [Git history and checkpoint dates](DEVELOPMENT.md) document when the combined files entered the repository and when the models were saved.

## Shangyi Zhou (sz3517)

| Responsibility | Code and results |
| --- | --- |
| CIFAR-10 preparation | [Split and normalize the data](src/prepare_data.py#L8-L42). The [saved split](data/cifar10_split.npz) reserves 500 images per class for validation and uses only the 45,000 training images to compute channel statistics. |
| Data augmentation and training pipeline | Compare the input pipelines for the [baseline](src/train_baseline_symmetric.py#L47-L69) and [RepVGG](src/train_repvgg.py#L47-L69). Both apply random cropping and horizontal flips only during training. |
| Baseline architecture and training | The [plain CNN](src/train_baseline_symmetric.py#L74-L115) uses eight convolutional blocks across four stages. The [seed-42 log](results/baseline_symmetric/training_log.csv) and [seed-123 log](results/baseline_seed123/training_log.csv) record 50 epochs each. |
| Learning curves | The [plotting script](src/plot_training.py) compares training and validation [accuracy](results/figures/accuracy_curves.png) and [loss](results/figures/loss_curves.png) for the two seed-42 models. |

**Report.** [Sections I and III](E4040.2026Fall.LION.report.fj2337.qq2150.sz3517.pdf#page=1) introduce the research questions and classification task. [Sections IV-A through IV-C](E4040.2026Fall.LION.report.fj2337.qq2150.sz3517.pdf#page=2) cover preprocessing, the baseline and training. [Section V-B](E4040.2026Fall.LION.report.fj2337.qq2150.sz3517.pdf#page=4) interprets training time and Figures 3 and 4.

## Qing Qin (qq2150)

| Responsibility | Code and results |
| --- | --- |
| RepVGG architecture and training | The [multi-branch block](src/train_repvgg.py#L75-L138) adds an identity path when the shapes match. The [seed-42](results/repvgg/summary.json) and [seed-123](results/repvgg_seed123/summary.json) runs reached 89.52% and 89.18% validation accuracy. |
| Batch normalization folding | [`fold_conv_bn`](src/fuse_repvgg.py#L16-L24) uses the stored mean and variance to compute the equivalent kernel and bias. |
| Structural reparameterization | [`fuse_block`](src/fuse_repvgg.py#L27-L69) centers the 1×1 kernel, adds the optional identity kernel and combines the branches. [`build_fused_model`](src/fuse_repvgg.py#L72-L140) constructs the inference model. |
| Block equivalence | The [block test](src/test_repvgg_fusion.py#L114) compares outputs for equal channels, a change in stride and a change in channels. It uses absolute and relative tolerances of 0.0001. |

**Report.** [Section II](E4040.2026Fall.LION.report.fj2337.qq2150.sz3517.pdf#page=1) reviews the original paper and related work. [Sections IV-B and IV-E](E4040.2026Fall.LION.report.fj2337.qq2150.sz3517.pdf#page=2) describe the RepVGG architecture and derive the fusion equations.

## Fangzhuo Jin (fj2337)

| Responsibility | Code and results |
| --- | --- |
| Branch ablations | Compare the [full block](src/train_repvgg.py#L108-L118) with the blocks that omit the [1×1 branch](src/train_ablation_no_1x1_seed42.py#L108-L118) or [identity branch](src/train_no_identity.py#L108-L118). The [seed-42](results/ablation_evaluation/test_results.json) and [seed-123](results/ablation_evaluation/test_results_seed123.json) files record both comparisons. |
| Test evaluation and aggregation | The [seed-42 evaluation](src/evaluate_test.py) and [seed-123 evaluation](src/evaluate_seed123.py) supply the [results notebook](project.ipynb). Mean test accuracy was 89.75% for the baseline and 88.42% for RepVGG. |
| Full-model equivalence | The [validation loop](src/fuse_repvgg.py#L147-L215) checks the entire network. Predictions agreed on all [5,000 validation images](results/repvgg_fusion/validation_equivalence.json) and [10,000 test images](results/final_evaluation/test_results.json) for seed 42. |
| CPU inference benchmarking | The [timing script](src/benchmark_repvgg.py#L46) compares original and fused models. With [oneDNN disabled](results/benchmark/benchmark_results_onednn_off.json), median latency fell from 2.60 to 2.02 ms at batch size 1 and from 32.72 to 23.83 ms at batch size 64. |

**Report.** [Sections IV-D and IV-F](E4040.2026Fall.LION.report.fj2337.qq2150.sz3517.pdf#page=2) explain the workflow and tests. [Sections V-A](E4040.2026Fall.LION.report.fj2337.qq2150.sz3517.pdf#page=3), [V-C and V-D](E4040.2026Fall.LION.report.fj2337.qq2150.sz3517.pdf#page=4) present classification, fusion and timing results. [Sections VI-A and VI-B](E4040.2026Fall.LION.report.fj2337.qq2150.sz3517.pdf#page=5) discuss the original paper and branch ablations.
