"""Seed inner validation, training and native 2D workers for Sections 4.1, 4.2 and 4.7."""

import os
import random
import sys
from collections.abc import Mapping

import numpy as np


def inner_seed(splits: Mapping[str, int | float], fold: int) -> int:
    """Keep inner validation independent of the training seed."""
    return int(splits["inner_seed"]) + int(splits["inner_fold_multiplier"]) * fold


def fold_seed(seed: int, fold: int, multiplier: int) -> int:
    """Derive the benchmark model and training sampler seed."""
    return seed + multiplier * fold


def batch_rng(seed: int, epoch: int, batch: int) -> np.random.Generator:
    """Reconstruct a benchmark batch independently of prefetch order."""
    return np.random.default_rng(np.random.SeedSequence([seed, epoch, batch]))


def mitoem_rng(seed: int, global_batch: int, *, training: bool) -> np.random.Generator:
    """Use separate training and validation streams indexed by global batch."""
    return np.random.default_rng(np.random.SeedSequence([seed, global_batch, int(not training)]))


def configure_tensorflow(seed: int, cublas_workspace: str) -> None:
    """Initialize the custom-model process before importing TensorFlow or Keras."""
    if "tensorflow" in sys.modules or "keras" in sys.modules:
        raise RuntimeError("Configure determinism before importing TensorFlow or Keras")
    os.environ.update(
        PYTHONHASHSEED=str(seed),
        TF_DETERMINISTIC_OPS="1",
        TF_CUDNN_DETERMINISTIC="1",
        TF_ENABLE_ONEDNN_OPTS="0",
        CUBLAS_WORKSPACE_CONFIG=cublas_workspace,
    )
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    tf.config.optimizer.set_jit(False)


def reset_model(seed: int) -> None:
    """Clear Keras state and reseed immediately before constructing each model."""
    import tensorflow as tf

    tf.keras.backend.clear_session()
    # Hash seeding at runtime affects child interpreters only.
    os.environ["PYTHONHASHSEED"] = str(seed)
    tf.keras.utils.set_random_seed(seed)


def configure_nnunet(seed: int, *, workers: int, cpu_threads: int) -> None:
    """Set the original worker controls in a fresh native nnU-Net process."""
    if "torch" in sys.modules:
        raise RuntimeError("Configure the native worker before importing PyTorch")
    os.environ.update(
        nnUNet_compile="false",
        nnUNet_n_proc_DA=str(workers),
        OMP_NUM_THREADS=str(cpu_threads),
    )
    import torch

    torch.set_num_threads(cpu_threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
