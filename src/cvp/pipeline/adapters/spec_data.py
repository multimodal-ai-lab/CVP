"""The data of the spec models (adapters/spec.py): each model's label-free fit pool and its test set.

    <name>_pool(seed, teacher) -> (dataset, n_fit): the pool's fit rows, then its holdout rows, under the eval
        transform; every row carries its stable id (TRUE_ID). The pool is the N_POOL draw of the CVP fits and their
        80 / 20 split (HOLD): class-stratified on the image sets, one seeded shuffle on VQAv2. `teacher` lists the
        train teacher's files (pools drawn from the teacher's rows read their ids).
    <name>_test(seed) -> the test set under the eval transform, in the order of the stored MC reference.

The sets come from cvp.data (task_data, the VQA classes).
"""
import numpy as np

from cvp.data.base import stratified_split, task_data

TRUE_ID = "__true_id__"   # the stable row id the teachers are keyed by
N_POOL = 10000            # the fit pool's size
HOLD = 0.2                # its holdout fraction


def _split(pool, labels, seed: int):
    """The pool's stratified N_POOL draw: (fit rows then holdout rows, n_fit)."""
    fit, hold = stratified_split(range(len(pool)), labels, min(N_POOL, len(pool)), HOLD, seed)
    return pool.select(fit + hold), len(fit)


def _cifar10(seed: int):
    return task_data("cifar10").setup(seed)


def cifar10_pool(seed: int, teacher: list) -> tuple:
    """The 40k training images in a stratified order (ids: their train index), then the stratified pool draw."""
    dm = _cifar10(seed)
    train = dm.train
    picks, _ = stratified_split(range(len(train)), train["label"], min(40000, len(train)), 0.0, seed)
    pool = train.select(picks).add_column(TRUE_ID, [int(i) for i in picks])
    ds, n_fit = _split(pool, pool["label"], seed)
    return dm.with_preprocess(ds, False), n_fit


def cifar10_test(seed: int):
    dm = _cifar10(seed)
    return dm.eval_view(dm.test)


def _cifar100(seed: int):
    return task_data("cifar100_224").setup(seed)


def cifar100_pool(seed: int, teacher: list) -> tuple:
    """The first 20k training images (ids: their train index) that the teacher covers, then the pool draw."""
    dm = _cifar100(seed)
    n = min(20000, len(dm.train))
    pool = dm.train.select(range(n)).add_column(TRUE_ID, list(range(n)))
    covered = set()
    for f in teacher:
        with np.load(f) as z:
            covered.update(int(q) for q in z["question_id"])
    pool = pool.select([i for i, q in enumerate(pool[TRUE_ID]) if q in covered])
    ds, n_fit = _split(pool, pool["fine_label"], seed)
    return dm.with_preprocess(ds, False), n_fit


def cifar100_test(seed: int):
    dm = _cifar100(seed)
    return dm.eval_view(dm.test)


def _nlvr2(seed: int):
    return task_data("nlvr2", processor_checkpoint="Raghavan/beit3_base_patch16_224_nlvr2").setup(seed)


def nlvr2_pool(seed: int, teacher: list) -> tuple:
    """The first 20k training pairs (ids: their position), then the pool draw."""
    dm = _nlvr2(seed)
    n = min(20000, len(dm.train))
    pool = dm.train.select(range(n)).add_column(TRUE_ID, list(range(n)))
    ds, n_fit = _split(pool, pool["label"], seed)
    return dm.with_preprocess(ds, False), n_fit


def nlvr2_test(seed: int):
    dm = _nlvr2(seed)
    return dm.eval_view(dm.test)


def _vqa(checkpoint: str, seed: int):
    return task_data("vqav2", processor_checkpoint=checkpoint).setup(seed)


def vqa_pool(checkpoint: str, n_train: int | None, seed: int, teacher: list) -> tuple:
    """The first n_train training questions (None: as many as the validation split holds) in one seeded shuffle;
    its first N_POOL rows, the last HOLD of them the holdout (ids: question_id)."""
    dm = _vqa(checkpoint, seed)
    n = len(dm.val) if n_train is None else min(n_train, len(dm.train))
    shuffled = dm.train.select(range(n)).shuffle(seed=seed)
    n = min(N_POOL, len(shuffled))
    return dm.with_preprocess(shuffled.select(range(n)), False), n - round(n * HOLD)


def vqa_test(checkpoint: str, n: int, seed: int):
    """The first n test questions of one seeded shuffle, the set of the VQA models' MC references."""
    dm = _vqa(checkpoint, seed)
    return dm.with_preprocess(dm.test.shuffle(seed=seed).select(range(n)), False)
