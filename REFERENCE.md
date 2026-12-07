# CVP reference

This file gives the details that [README.md](README.md) leaves out. The paper
([arXiv:2606.16214](https://arxiv.org/abs/2606.16214)) explains the method and the protocol.

## What CVP does

CVP replaces Monte Carlo (MC) weight sampling in a Bayesian neural network with one forward pass. The pass carries
the mean and the variance of every activation through closed-form moment maps. One variance scale at the output of
every layer corrects the propagated variance. A fit without labels sets these scales: it matches the MC predictive
distribution of the same posterior.

## Install notes

- The Transformers patch adds a BEiT-3 model and a static-shape ViLT.
- The ivon-experiments patch makes its `common` package (the CNN models and their data loaders) installable. With
    the patch, the loaders read CIFAR-10, CIFAR-100 and Tiny ImageNet from Hugging Face datasets at a fixed revision.
- The quickstart stores CIFAR-10 in the Hugging Face cache (`~/.cache/huggingface`, or `$HF_HOME` when it is set).
    With the extracted copy, the cache takes about 280 MB. No environment variable is necessary.
- Two warnings are harmless: one says that the hub requests are unauthenticated, and one says that `pin_memory` has
    no accelerator on a CPU.

## Quickstart and tests

`quickstart.py` fits no variance scale, so every scale is 1. Its options are `--n` (test images, 1000) and `--s`
(MC draws, 32). The ResNet-20 quickstart takes about 1.5 minutes on a CPU.

```bash
uv run pytest            # the fast tests on CPU: the moment maps against MC, the pipeline
uv run pytest -m ""      # every test; the tests with the mark gpu need CUDA
uv run pytest -rs        # prints the reason of every skipped test
```

`uv run pytest` takes about 4 minutes on one CPU core. All 473 tests pass, and 19 skip. A test skips when it needs
checkpoints, fits or reports that this repository does not include. `uv run pytest -m ""` adds the slow tests (about
7 minutes on CPU), and more tests skip there for the same reason.

## The label-free pipeline

The pipeline `cvp.pipeline` runs the paper's protocol for one model and one seed. No fit in it uses labels. It has
three steps:

1. `capture` draws the MC teacher and the MC test reference. The teacher is the MC predictive distribution (256
    weight draws) on an unlabelled fit pool. The reference is the same distribution on the test set.
2. `fit` fits every fitted method to the teacher.
3. `score` compares every method with the MC reference and with the test labels.

```bash
export NVIDIA_TF32_OVERRIDE=0
uv run -m cvp.pipeline.run --models cifar10_resnet20_ivon --seeds 0 --steps capture fit score --methods paper --report report --dry_run
uv run -m cvp.pipeline.run --models cifar10_resnet20_ivon --seeds 0 --steps capture fit score --methods paper --report report
uv run -m cvp.pipeline.inventory --models cifar10_resnet20_ivon --seeds 0
```

- `--methods` selects the methods (one per row of a report).
- `--dry_run` prints the plan of each step and method on CPU and computes nothing. In this plan, "no fit" means that
    the step will fit the method.
- `--methods paper` runs the ten methods of the paper. It takes about 58 minutes on one A100. Most of this time goes
    to the learning-rate grids of the three distilled students.
- `cvp.pipeline.inventory` lists the inputs that exist, on CPU.

Each step skips the files that exist. Each method gets one report row with its fidelity to MC and its label metrics.

## Data

The quickstart and the six shipped posteriors need no manual download. The other models read their data as follows.
Run every script from the root of this repository.

| Data | Models | How to get it |
| --- | --- | --- |
| CIFAR-10, CIFAR-100, Tiny ImageNet | the CNNs, the ViTs trained from scratch | automatic: the code downloads them from the Hugging Face Hub at a fixed revision (`uoft-cs/cifar10`, `uoft-cs/cifar100`; Tiny ImageNet through the ivon-experiments patch) |
| DTD, RESISC45, ImageNet-R | the fine-tuned ViT-B/16 | automatic, from the Hub (`jxie/dtd`, `timm/resisc45`, `axiong/imagenet-r`) |
| ISIC 2019, EyePACS, APTOS 2019 | `isic2019_*`, `eyepacs_vitb16_ivon` | download the ISIC 2019 challenge archives into `data/isic2019/` and the Kaggle EyePACS (and APTOS 2019) files into `data/eyepacs/` (`data/aptos2019/`), then run `uv run scripts/prepare_medical_datasets.py`. It writes each set as a saved Hugging Face dataset in `data/<set>/hf` |
| VQAv2 (COCO 2014 images), AdVQA | `vqav2_*` | download them from visualqa.org, cocodataset.org and adversarialvqa.org into `data/raw/`, then run `uv run scripts/data/preprocess_vqav2.py`. The split of the validation questions is in `data/vqav2/splits/` |
| NLVR2 | `nlvr2_beit3_ivon` | request the images at lil.nlp.cornell.edu/nlvr, put them into `data/raw/`, then run `uv run scripts/data/preprocess_nlvr2.py` |
| ImageNet (ILSVRC 2012) | `imagenet_resnet50_ivon` | run `uv run scripts/_download_imagenet_val_hf.py`. It needs access to `ILSVRC/imagenet-1k` on the Hugging Face Hub, and it writes and packs the validation images and their labels. `uv run scripts/unpack_imagenet_train_subset.py` packs the training subset of the fits from the ImageNet training archive. The folds are in `data/imagenet/split_*/` |
| OpenBookQA, ARC-Challenge | the Llama-2 models | automatic, through the code of ivon-lora and bayesian-peft |
| UCI regression sets | `experiments/uci/` | automatic: `ucimlrepo` downloads them, and the code keeps a copy in `data/uci/` |

## Applying CVP to a new architecture

A CVP model ("twin") is the network with every layer replaced by a moment map. A moment map takes a `ParamPair` (the
mean and the variance of every unit) and returns a `ParamPair`. [Moment maps](#moment-maps) lists them.

1. `cvp.pipeline.convert.convert(net, variances, policy, example)` builds the twin. It traces the model with torch.fx
    and maps every node to its moment map. `cvp.models.loaders.ivon_var_dict(net, optimizer)` reads `variances`
    (the posterior variance of each parameter) from an IVON optimizer state.
2. The `Policy` (`CNN`, `RN50` or `VIT` in `convert.py`) puts the variance scales at the output of every layer and
    on the logits. Where an output enters a normalization layer or an activation, the scale goes at that input.
3. Write an adapter for the model and add one row to `MODELS` in `src/cvp/model_table.py`. Then every pipeline
    step runs on it. `src/cvp/pipeline/adapters/base.py` documents the interface; `adapters/cnn.py` is the shortest.

An op without a moment map stops the build, and `convert.unmapped` lists every such op. Three wrappers in
`generic.py` cover such a layer:

- `ElementwiseCVP(fn)` takes an elementwise function.
- `DeltaModuleCVP(module)` takes any differentiable layer (first order).
- `SampledModuleCVP(module, n_samples)` takes a layer that mixes units.

A dedicated moment map is cheaper: follow the example of `activations.py`. To check a new twin, follow
`tests/pipeline/test_convert.py`. With all variances zero, the propagated mean must equal the network's logits. The
propagated variance must match the variance over MC weight draws.

## Posteriors, fits and reports

This repository ships six small posteriors (see [Shipped posteriors](#shipped-posteriors)). The other posteriors of the
paper are on the Hugging Face Hub, one repository per model family. For each model, the Hub holds:

- the posterior of its first seed;
- the fitted variance scales of CVP and Streamlining for that seed (`fit_<method>_seed<N>.pt`), so that the score step
    runs without a capture and a fit;
- the reports of every seed (`report_seed<N>.json`), with the scores of every method in the paper.

`download_posteriors.py` puts these files where the pipeline reads them and skips files that already exist:

```bash
uv run download_posteriors.py                            # the models and their repositories
uv run download_posteriors.py --models dtd_vitb16_ivon   # one model
uv run download_posteriors.py --models all               # every model, about 19 GB
```

Three repositories are gated because of the terms of their data or base network: `cvp-medical-ivon` (ISIC 2019:
CC BY-NC 4.0), `cvp-imagenet-resnet50-ivon` (ImageNet: non-commercial research) and `cvp-llama2-lora` (the Llama 2
Community License). Accept the terms on the repository's Hugging Face page, then log in with `hf auth login` before
you download these models.

The posteriors of the BEiT-3 NLVR2 model and the Llama-2 models go into the folders of their own code bases (see
[Layout](#layout)). The Llama-2 models also need the base network `meta-llama/Llama-2-7b-hf`, which you download from
Hugging Face after you accept its license. The EyePACS posterior (`eyepacs_vitb16_ivon`) is not released, because the
Kaggle competition terms restrict the use of its data; its fits and reports are. The per-example predictions of the paper are not on the Hub: the score
step recomputes them from a posterior and its fit.

The patch `third_party/ivon-experiments-a8d8276-hf-data.patch` changes code of ivon-experiments, which is under the
GPL-3.0 license; the patch itself is under GPL-3.0 too.

Each posterior is a fine-tuned or trained network. It follows the license of its base network (ViT-B/16 and ViLT:
Apache-2.0; BEiT-3: MIT; Llama 2: the Llama 2 Community License) and the terms of its training data. For example,
ISIC 2019 is CC BY-NC 4.0, and ImageNet allows only non-commercial research. The model card of each Hub repository
gives these terms.

This repository does not include:

- The training scripts of the posteriors. The CNNs come from ivon-experiments' `train.py`, and the Llama-2 posteriors
    from ivon-lora and bayesian-peft.
- The stored MC captures (teachers and test references) of the paper's models.
- The hyperparameter searches of the posteriors, the timing runs across GPUs, and the scripts of the paper's
    figures and tables.

## Layout

| Path | Content |
| --- | --- |
| `src/cvp/models/` | the networks and checkpoint loaders; `cvp/` the moment maps; `twins/` the hand-written twins of the VLMs and the Llama-2 models |
| `src/cvp/pipeline/` | the driver `run.py`, `capture.py`, the converter `convert.py` / `convert_hf.py`, `adapters/`, `methods/`, `views/` |
| `src/cvp/evaluation/` | the metrics (`fidelity.py`) and the report format (`reports.py`) |
| `src/cvp/sampling/`, `src/cvp/data/` | the MC weight sampler `FlatSampler`, the data modules |
| `tests/` | unit and integration tests (`core/`, `sampling/`, `pipeline/`, `evaluation/`, `data/`) |
| `checkpoints/`, `results/bench/flops/` | the six shipped posteriors, the FLOP counts per architecture that the score step reads |
| `experiments/uci/` | UCI regression (KL and NLPD gap to MC); its MLP checkpoints are not included |
| `scripts/` | data preparation for VQAv2, NLVR2 and the ImageNet validate / test folds |

## Models

| Family | Model ids | Notes |
| --- | --- | --- |
| CNNs trained with ivon-experiments | `<set>_<arch>_ivon`, set `cifar10` / `cifar100` / `tinyimagenet`, arch `resnet20` / `preresnet110` / `resnet18wide` / `densenet121` | every step |
| ViTs trained from scratch | `cifar100_vitti4_ivon`, `cifar100_vits4_ivon` | every step |
| Fine-tuned ViT-B/16 | `<set>_vitb16_ivon` (`dtd`, `resisc45`, `isic2019`, `eyepacs`), `dtd_vitb16_last2_ivon`, `resisc45_vitb16_last2_ivon` | every step |
| ResNet-18 from scratch | `isic2019_resnet18_ivon` | every step |
| ImageNet ResNet-50 | `imagenet_resnet50_ivon` | `capture --steps port` reads its stored MC captures |
| Fine-tuned transformers and VLMs | `cifar10_vitsubtiny_ivon`, `cifar100_vitb16_ivon`, `nlvr2_beit3_ivon`, `vqav2_vilt_ivon`, `vqav2_beit3_ivon` | `capture --steps port` reads their stored MC captures; `capture --native_out <dir>` captures them anew |
| KFAC Laplace ViT-B/16 | `cifar100_vitb16_laplace` | as the row above, on a KFAC posterior |
| Llama-2-7B with LoRA posteriors | `obqa_llama2_lora_ivon`, `arcc_llama2_lora_ivon`, `obqa_llama2_lora_blob`, `arcc_llama2_lora_blob` | in the environments of their own code bases (see below) |

The model table `src/cvp/model_table.py` registers every model id and gives its seeds. The VLMs and the Llama-2
models have no seed 0. The VQAv2 models have one sigmoid per answer, and Proxy-EnD2 does not apply to this head.

The Llama-2 models run in the environments of `team-approx-bayes/ivon-lora` and `Wang-ML-Lab/bayesian-peft`, at
`../ivon-lora` and `../bayesian-peft`. `cvp.pipeline.run` starts the same command again with that environment's
Python. `uv run pytest tests/core/test_llama_cvp.py` checks the LoRA twin of a tiny random Llama against MC on CPU.

## Methods and metrics

| Method | Name | What it is |
| --- | --- | --- |
| MAP | `map` | the posterior mean network |
| MAP + T | `map_T` | one softmax temperature on the MAP network, fitted to the teacher |
| MAP + VS | `map_VS` | vector scaling `w z + b` of the MAP logits, fitted to the teacher |
| CVP | `cvp` (`cvp_k1`: all scales 1) | CVP's moment maps, one scale at every layer output, sampled softmax output |
| Streamlining | `streamlining` (`streamlining_k1`) | Delta-method activations, linearized normalization, probit output, one scale on the logit variance |
| Distilled students | `bdk`, `ledd`, `pend2` | a LoRA student on the teacher mean (BDK), L-EDD and Proxy-EnD2 on the MAP network |

The fit draws 10,000 unlabelled inputs from the teacher's pool, or the whole pool when it is smaller. It holds out
20 % of them for early stopping. CVP and Streamlining fit with Adam at the learning rate 0.01 on every model. The
students tune their learning rate on the first seed, and the later seeds reuse the winner.

| Report field | Metrics |
| --- | --- |
| Fidelity to MC | KL divergence from MC, energy distance; absolute differences in confidence, entropy and mutual information; correlations of entropy and mutual information with MC |
| Label metrics | NLL, accuracy (a fraction), ECE, ACE, AURC, Brier score, coverage at risk `C@<risk>`; ECE, ACE, AURC and `C@<risk>` in percent; on VQAv2, BCE and the VQA score replace NLL and accuracy |
| Cost | FLOPs relative to MAP |

## Method names

The name grammar in `src/cvp/pipeline/methods/__init__.py` also gives the ablations:

| Result | Method names |
| --- | --- |
| Moment-map ablation (one of CVP's maps swapped for Streamlining's, or back), scale placement | `<maps>_<placement>`, e.g. `act_k1`, `noout_layer`, `cvp_logit`, `cvp_prenl_chan`; the group `abl` (`--methods abl --report abl`) |
| Distillation budget (the fit on N unlabelled inputs) | `<method>_n<N>`, e.g. `cvp_n1000`; the group `budget` |
| Calibrated MC with m draws | `mc<m>_T`, `mc<m>_alpha`; the group `mc` |
| Fit on labels or on the validation split | the suffixes `_obj-nll` and `_on-val` |

## Settings and options

| Setting or option | Effect |
| --- | --- |
| `NVIDIA_TF32_OVERRIDE=0` (environment) | exact fp32; every pipeline step except `--dry_run` requires it |
| `CVP_CNN_CKPT_ROOT` (environment) | another root for the CNN checkpoints, in the layout of `checkpoints/ivon_cnn` (the default, the shipped checkpoints) |
| `CVP_FUSED_ATTENTION` (environment) | `1` (the default): on a GPU, the attention of CVP and Streamlining runs as fused kernels that never store the attention matrix (the same outputs, less memory); `0`: the explicit attention. Fits with gradients and CPU runs always use the explicit attention |
| `IVON_EXPERIMENTS`, `UNILM_IVON`, `IVON_LORA`, `BAYESIAN_PEFT` (constants in `src/cvp/pipeline/config.py`) | sibling folders of this directory by default: ivon-experiments, the BEiT-3 NLVR2 checkpoints (`beit3/checkpoints/`), ivon-lora and bayesian-peft; edit them for another location |
| `run --models`, `--seeds` | narrow the run; without them, the run covers every model and seed that has its inputs |
| `run --steps`, `--methods`, `--report <name>` | the defaults are `fit score`, `paper` and `rescore` (the report file `<name>_seed<N>.json`) |
| `run --gpus N` | split the capture and score steps over N GPUs |
| `capture --shard K N`, then `capture --steps merge` | a sharded capture and the merge of its shards |

`uv run -m cvp.pipeline.run --help` lists every option. Every script also runs without arguments. Its settings are
the constants below its imports.

## Output files

The pipeline writes into `results/<model id>/`. These are the files for seed 0 and `--report report`:

| Step | Files |
| --- | --- |
| `capture` | the teacher `teacher_train_seed0_mc256.npz`; the test reference `test_ref_seed0_mc256.npz`, with its MC-m curve `test_ref_seed0_mc256_curve.json` and its draws `test_ref_seed0_mc256_draws.npz` |
| `fit` | one `fit_<method>_seed0.pt` for each fitted method, e.g. `fit_cvp_seed0.pt` |
| `score` | `report_seed0.json` (every metric of every method) and `predictions_seed0.npz` (the records per example) |

Every fit stores `log_T`, the log of the scale `T` on the standard deviation. The variance is multiplied by
`kappa = T^2`.

## Shipped posteriors

The six shipped IVON posteriors are seed 0 of these models:

- `cifar10_vitsubtiny_ivon` (a small ViT) and `cifar100_vitti4_ivon` (ViT-Ti/4 from scratch), in
    `checkpoints/<model id>/seed0/checkpoint.pt`;
- `cifar10_resnet20_ivon`, `cifar100_resnet20_ivon`, `tinyimagenet_resnet20_ivon` and `cifar100_densenet121_ivon`,
    in `checkpoints/ivon_cnn/<set>/ivon/<arch>/0/checkpoint.pt`.

The two CIFAR-10 checkpoints keep the IVON momentum buffer. The four others have a zero buffer, which keeps the
archive small. Only training reads this buffer.

## Moment maps

The files are in `src/cvp/models/cvp/`. `MapConfig` in `config.py` selects the moment map of each layer type, and a
`MapSet` sets them per layer. `cvp.pipeline.convert_hf` builds the twins of the Hugging Face ViT-B and the VLMs.

| File | Moment maps |
| --- | --- |
| `pair.py` | `ParamPair` (`ParamPair.from_mean(x)` for a deterministic input); `residual(x, f)` for `x + f(x)` |
| `linear.py` | `LinearLayerCVP`, `Conv2dCVP`, `EmbeddingCVP`, `LoRALinearCVP`; weight variances in `weight_var`, `bias_var` |
| `activations.py` | `ActivationFunctionCVP(act)` for GELU, ReLU and tanh; `TLUCVP`; `swiglu_cvp` |
| `norms.py` | `LayerNormCVP`, `rmsnorm_cvp`, `FilterResponseNormCVP` (FRN), `BatchNormCVP` |
| `pooling.py`, `attention.py` | `MaxPool2dCVP`; `attention_moments`, `noisy_query_attention`, `rope_cvp` (RoPE) |
| `readout.py`, `covariance.py` | `final_softmax(logits)`; `CovPair` and the `cov_forward` mixins for a full covariance |
