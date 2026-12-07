# CVP: Monte Carlo predictive uncertainty in a single pass

<p align="center">
  <img src="teaser.png" width="420" alt="One CVP pass comes close to Monte Carlo sampling at a fraction of its cost">
</p>

This is the code for the paper [Towards Monte Carlo Uncertainty in One Forward Pass: Calibrated Variance Propagation
for Bayesian Deep Learning](https://arxiv.org/abs/2606.16214) by Tobias Jan Wieczorek, Leon de Andrade, Thomas Möllenhoff and Marcus
Rohrbach. If the paper or this code helps your work, please cite it ([BibTeX](#citation)).

A Bayesian neural network gives reliable uncertainty, but only with many forward passes over sampled weights
(Monte Carlo sampling, MC). CVP (calibrated variance propagation) needs one pass. It carries the mean and the
variance of every activation through the network. The propagated variance is not exact, so one scale per layer,
fitted to MC without labels, corrects it. At about the cost of three forward passes, CVP is as close to MC as 50 samples on image classifiers.

This repository holds the CVP library, the paper's pipeline and six small posteriors to try it.
[REFERENCE.md](REFERENCE.md) gives the details.

## Install

You need Python 3.13 and [uv](https://docs.astral.sh/uv/). Run every command from the root of this repository.

CVP needs two other code bases next to this repository. Clone them as folders, not as symbolic links. Then apply
the two patches and install the environment:

```bash
git clone --depth 1 --branch v5.16.1 https://github.com/huggingface/transformers ../transformers
git -C ../transformers apply "$PWD/third_party/transformers-v5.16.1-beit3-vilt.patch"
git clone https://github.com/team-approx-bayes/ivon-experiments ../ivon-experiments
git -C ../ivon-experiments checkout a8d8276
git -C ../ivon-experiments apply "$PWD/third_party/ivon-experiments-a8d8276-hf-data.patch"
uv sync
```

## Quickstart

The quickstart compares three predictions on the CIFAR-10 test set: the MAP network, Monte Carlo (MC) sampling with
32 weight draws, and one CVP pass. It runs on a CPU in about 2.5 minutes.

```bash
uv run quickstart.py                                 # the CIFAR-10 ViT
uv run quickstart.py --model cifar10_resnet20_ivon   # the CIFAR-10 ResNet-20
```

The first run downloads CIFAR-10 (about 145 MB) into the Hugging Face cache. It prints a table like this one. The
seconds depend on your machine:

```text
cifar10_vitsubtiny_ivon, 1000 test images, cpu
  method       accuracy     NLL  KL(MC || method)  seconds
  MAP             81.20  0.5315           0.14140      3.2
  MC-32           82.40  0.4690           0.00000    119.0
  CVP, 1 pass     82.40  0.4629           0.02718     14.2
```

CVP comes much closer to MC than MAP does (the column "KL(MC || method)"), and it needs one pass instead of 32.
On the ResNet-20, CVP is also closer to MC than MAP. The KL from MC is 0.0290 for MAP and 0.0178 for CVP.

To run the tests on a CPU (about 4 minutes):

```bash
uv run pytest
```

## Run the paper's pipeline on one model

The pipeline has three steps. `capture` samples the MC predictions, `fit` fits every method to them without labels,
and `score` compares every method with MC and with the test labels. These commands run it on the shipped CIFAR-10
ResNet-20:

```bash
export NVIDIA_TF32_OVERRIDE=0
uv run -m cvp.pipeline.run --models cifar10_resnet20_ivon --seeds 0 --steps capture fit score --methods map map_T cvp --report report
```

- Keep the `export` line. The pipeline needs exact fp32, and this line turns off TF32 on NVIDIA GPUs.
- The run takes less than 8 minutes on one A100. It writes its results into `results/cifar10_resnet20_ivon/`.
- `--methods paper` runs all ten methods of the paper instead (about 58 minutes).

[REFERENCE.md](REFERENCE.md) explains the options, the output files and how to apply CVP to a new network.

## License

The code is under the MIT License (see `LICENSE`). The patch
`third_party/ivon-experiments-a8d8276-hf-data.patch` changes code of
[ivon-experiments](https://github.com/team-approx-bayes/ivon-experiments), which is under the GPL-3.0 license, so this
patch is under GPL-3.0 too. Each posterior also follows the license of its base network and the terms of its training
data. [REFERENCE.md](REFERENCE.md#posteriors-reports-and-predictions) lists them.

## Citation

```bibtex
@article{wieczorek2026cvp,
  title         = {Towards {Monte Carlo} Uncertainty in One Forward Pass: Calibrated Variance Propagation for Bayesian Deep Learning},
  author        = {Wieczorek, Tobias Jan and de Andrade, Leon and M{\"o}llenhoff, Thomas and Rohrbach, Marcus},
  journal       = {arXiv preprint arXiv:2606.16214},
  year          = {2026},
  eprint        = {2606.16214},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2606.16214}
}
```
