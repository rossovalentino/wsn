"""Local benchmark datasets and deterministic synthetic generators."""

from .bpe_lm import ResumableTokenLoader, ShardedTokenDataset
from .code_lm import CACHE, CodeLM, build_code_corpus, default_code_roots
from .compositional import (
    CODE_VOCAB,
    MULTI_JOINT_VOCAB,
    OCC3D_DIM,
    code_trace_batch,
    multi_joint_batch,
    occluded_3d_batch,
)
from .synthetic import (
    CURRENT,
    JOINT_VOCAB,
    KEYS,
    ORIGINAL,
    TW_VOCAB,
    WRITE,
    _group,
    joint_batch,
    joint_labels,
    mqar_batch,
    perm_batch,
    physics_dataset,
    tw_dataset,
)

__all__ = [
    "CACHE",
    "CODE_VOCAB",
    "CURRENT",
    "CodeLM",
    "JOINT_VOCAB",
    "KEYS",
    "MULTI_JOINT_VOCAB",
    "OCC3D_DIM",
    "ORIGINAL",
    "ResumableTokenLoader",
    "ShardedTokenDataset",
    "TW_VOCAB",
    "WRITE",
    "_group",
    "build_code_corpus",
    "code_trace_batch",
    "default_code_roots",
    "joint_batch",
    "joint_labels",
    "mqar_batch",
    "multi_joint_batch",
    "occluded_3d_batch",
    "perm_batch",
    "physics_dataset",
    "tw_dataset",
]
