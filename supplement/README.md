# Archived RepVGG experiments

The table numbers in this guide refer to the earlier supplementary study. The current [report](../E4040.2026Fall.LION.report.fj2337.qq2150.sz3517.pdf) uses the [TensorFlow B0 records](../results/tensorflow_b0/) for its analyses on pages 6–8.

These are AI-assisted research scripts, separated from Team LION's original TensorFlow project. The independent model is in [network.py](network.py). It follows [Ding et al., Sections 3 and 4](https://arxiv.org/pdf/2101.03697). Only the reference comparison imports the authors' model. No author source files, pretrained weights, lab credentials or raw images are distributed here.

## 1. Verify Tables VI–IX offline

From the repository root, run the following with Python and NumPy. No training, GPU or network access is needed.

```bash
python supplement/verify.py
```

[verify.py](verify.py) checks all 24 saved prediction arrays against the CSVs and logs in [results/supplement](../results/supplement/). It reproduces the two-seed means, masks the same four validation images and reconstructs the **training** comparisons from the shared completed epochs. It also checks the archived CPU transfer counts and the early pilot result. Regenerating the CPU transfer measurements themselves requires trained weights and the images.

## 2. Set up a separate training environment

The original lab ran Python 3.10 and FP32 PyTorch 2.10.0 with torchvision 0.25.0 on Hygon DCUs. Use a compatible accelerator build of these packages. The training commands use the PyTorch CUDA API, also available on the lab system. Results can vary across libraries and devices. The CPU checks and log verification do not require a GPU.

```bash
# From the repository root, on Linux
python3.10 -m venv .venv-supplement
source .venv-supplement/bin/activate
python -m pip install -r supplement/requirements.txt
mkdir -p supplement/work
cd supplement/work
```

All following commands run from this **work directory**. Keep archived records separate. Use a fresh working directory for repeat runs. Training refuses to overwrite an existing job directory. The serial launchers use device 0 by default. To parallelize, pass a separate job and device index per process. Always use the supplied [CIFAR split](../data/cifar10_split.npz) and [ImageNet selection](../results/supplement/selection.json).

## 3. CIFAR-10, Table VI

```bash
python ../suite_data.py cifar10
python ../cifar_lab.py --device 0
python ../score.py
```

[suite_data.py](suite_data.py) obtains the [official CIFAR-10 release](https://www.cs.toronto.edu/~kriz/cifar.html) through torchvision. [cifar_lab.py](cifar_lab.py) runs eight 20-epoch jobs with batch size 256, 45,000 training images and 5,000 validation images. It loads the best validation checkpoint and evaluates 10,000 test images with and without fusion. [train.py](train.py) supplies batched crops and flips. For one run, use `python ../cifar_lab.py --job 0 --device 0`. The job list is in the script.

## 4. Custom ImageNet validation, Tables VII and VIII

Use authorized copies of the [pinned ImageNet-1K WebDataset shards](https://huggingface.co/datasets/dark-xet/imagenet-1k-wds/tree/58c00d716858f814f5b92241551d612ae292ca9c). Only training shards 0000–0255 and validation shards 00–63 are referenced. Access and licensing depend on the dataset provider. A different ImageNet folder or another 100-class split will not match the archive.

```bash
python ../imagenet_data.py --list
# Use a directory containing the named local TARs.
python ../imagenet_data.py --shards /path/to/authorized/shards
# Alternatively, if images/train and images/val already exist, check the layout.
python ../imagenet_data.py
python ../mini100.py --device 0
python ../mini100.py --ablation --device 0
python ../score.py
```

[imagenet_data.py](imagenet_data.py) reads local files only. It restores the selected 12,800 training and 5,000 validation images under `images/{train,val}/NNNN/`, using the shard number and the image ordinal in each TAR. The fixed manifest uses seed 4040. The smaller set takes the first 32 of the 128 selected examples per class. The four known duplicate or overlapping validation files are excluded at scoring time. The raw metrics in each final.json use all 5,000.

[mini100.py](mini100.py) first runs eight jobs with 1,000 updates and batch size 128, then the second invocation runs eight jobs with 6,000 updates. For either command `--job 0` through `--job 7` select a single run. Table VIII uses the last epoch, with seeds 42 and 123 and four variants. `no_identity` adds only the 1×1 branch and `no_1x1` adds only the identity path to the 3×3 baseline.

## 5. Full B0 training snapshots, Table IX

[author_b0.py](author_b0.py) explicitly fetches the [MIT-licensed reference implementation](https://github.com/DingXiaoH/RepVGG/tree/eae7c5204001eaf195bbe2ee72fb6a37855cce33) when invoked as a script. It checks three SHA-256 digests before importing the model. The upstream files remain in the ignored `supplement/upstream/` directory. The adapter replaces the classifier and changes the CIFAR stem stride. Both implementations use the same training loop and no pretrained weights.

Place the [Stanford Tiny ImageNet ZIP](https://cs231n.stanford.edu/tiny-imagenet-200.zip) named `tiny-imagenet-200.zip` in the work directory. Use the same ImageNet subset as in section 4.

```bash
python ../author_b0.py
python ../suite_data.py tiny
# Skip the next line if the independent 60-epoch runs are already available.
python ../mini100.py --matched
for seed in 42 123; do
    python ../paired_b0.py mini author "$seed" 0 --matched
    python ../paired_b0.py tiny author "$seed" 0 --matched
    python ../paired_b0.py tiny full "$seed" 0 --matched
done
python ../score.py
```

[paired_b0.py](paired_b0.py) and [mini100.py](mini100.py) retain the planned 20- and 60-epoch learning-rate schedules when stopping at the matched windows. For the custom subset, average the 50-step records ending at steps 850 and 900. Tiny ImageNet uses epoch 6, ending at step 2,346. [score.py](score.py) computes seed-specific values and means from new results. It prefers matched logs if both matched and longer runs exist. These comparisons do not measure validation or test performance. Without `--matched`, the paired runs continue to the scheduled end and create new results beyond those in the report.

## 6. Additional checks and pilot

- For [check_pair.py](check_pair.py), prepare the three small datasets and the reference model. Put the official [CIFAR-100 Python archive](https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz) in the work directory and run `python ../suite_data.py cifar100` followed by `python ../check_pair.py`. This compares initialization, synthetic forward and backward passes and folding on CPU. There were no paired CIFAR training results.
- After the two independent full B0 checkpoints from section 4 are available, run `python ../cross_pair.py`. [cross_pair.py](cross_pair.py) transfers weights and batch-normalization buffers by branch and compares both graphs on 64 fixed images per checkpoint. It processes any other available complete B0 jobs as well. The reported 128 comparisons cover only the two independent subset checkpoints. The new weights must be generated locally. Only load checkpoints you trust.
- For the earlier 1,000-class pilot, use `python ../imagenet_data.py --pilot --shards /path/to/authorized/shards` in a separate work directory. This unpacks 320,292 training and 50,000 validation images. [paper_run.py](paper_run.py) uses the original 120-epoch schedule and stops after two epochs by default. Reproduce that run with `torchrun --standalone --nproc_per_node=8 ../paper_run.py --variants full --data images --subset images/subset.json --out pilot --stop-after 2`. See [pilot.json](../results/supplement/pilot.json) for the archived settings. The 9.84% result is the epoch-2 validation snapshot.
