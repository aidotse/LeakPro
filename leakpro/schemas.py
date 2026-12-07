#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Module that contains the schema definitions for the input handler."""

from typing import Annotated, Any, Callable, Dict, List, Literal, Mapping, Optional, Union

import numpy as np
import optuna
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, PlainSerializer, field_validator, model_validator
from torch.nn import Module
from torch.utils.data._utils.collate import default_collate, default_convert

from leakpro.risk.schemas import UseCaseProfile
from leakpro.utils.logger import logger
from leakpro.utils.names import safe_component
from leakpro.utils.safe_io import encode_param, normalize_param
from leakpro.utils.seed import MAX_SEED

ArrayOrScalar = Union[np.ndarray, np.integer, int, list]

# Free-form parameter dicts that are stored in JSON metadata (model_metadata.json, shadow-model
# metadata). NumPy scalars/arrays become plain Python values and tuples become lists. Tensors,
# torch.dtype, torch.device and torch.nn classes/functions are kept as objects and written as tagged
# JSON entries that are decoded back on load, so ``loss_cls(**params)`` and ``model_cls(**init_params)``
# get the same arguments after a round trip. Anything else is rejected when the schema is built
# (see leakpro.utils.safe_io.PARAM_TYPES_HELP).
JsonDict = Annotated[
    Dict[str, Any],
    AfterValidator(lambda v: normalize_param(v, "params")),
    PlainSerializer(encode_param, when_used="json"),
]


class JsonStoredModel(BaseModel):
    """Base for schemas written to JSON: NaN/inf are written as ``NaN``/``Infinity`` instead of ``null``.

    pydantic's default (``null``) would make a diverged run's ``loss: NaN`` unreadable on reload.
    Subclasses' own ``model_config`` is merged with this one.
    """

    model_config = ConfigDict(ser_json_inf_nan="constants")


#: DataLoader arguments that hold runtime objects. They are never stored in metadata params; a custom
#: ``collate_fn`` is recorded by name in :attr:`DataLoaderConfig.collate_fn` instead.
RUNTIME_ONLY_DATALOADER_ARGS = ("collate_fn", "worker_init_fn", "generator", "multiprocessing_context")


def callable_reference(fn: Any) -> Optional[str]:  # noqa: ANN401
    """Return a reference for a custom collate, or None for one of PyTorch's own.

    A function is recorded as ``'module:qualname'``. A callable object (e.g. ``CausalLMCollate(pad_token_id=0)``)
    is recorded as ``'module:Class()'``: it was built with arguments, so it cannot be looked up by name at
    audit time and must come from the input handler.
    """
    if fn is None or fn in (default_collate, default_convert):  # default_convert: DataLoader(batch_size=None)
        return None
    if isinstance(fn, str):
        return fn
    if hasattr(fn, "__qualname__"):
        return f"{getattr(fn, '__module__', '?')}:{fn.__qualname__}"
    cls = type(fn)
    return f"{cls.__module__}:{cls.__qualname__}()"


class OptimizerConfig(JsonStoredModel):
    """Schema for optimizer parameters."""

    name: str = Field(..., description="Optimizer name")
    params: Optional[JsonDict] = Field(default_factory=dict, description="Optimizer parameters")

    @field_validator("name", mode="before")
    @classmethod
    def lowercase_attack_type(cls, v: str) -> str:
        """Convert optimizer name type to lowercase."""
        return v.lower() if isinstance(v, str) else v

    model_config = ConfigDict(extra="forbid")  # Prevent extra fields


class LossConfig(JsonStoredModel):
    """Schema for loss function parameters."""

    name: str = Field(..., description="Loss function name")
    params: Optional[JsonDict] = Field(default_factory=dict, description="Loss function parameters")

    @field_validator("name", mode="before")
    @classmethod
    def lowercase_attack_type(cls, v: str) -> str:
        """Convert loss name type to lowercase."""
        return v.lower() if isinstance(v, str) else v

    model_config = ConfigDict(extra="forbid")  # Prevent extra fields

class DataLoaderConfig(JsonStoredModel):
    """Schema for the training DataLoader's parameters (batch size, shuffle, workers, ...)."""

    params: JsonDict
    collate_fn: Optional[str] = Field(
        default=None,
        description=(
            "'module:qualname' of the custom collate_fn used in training, or None for PyTorch's default. "
            "Only a name: at audit time the function is taken from the input handler's collate_fn or looked "
            "up by name in the user's own modules; nothing is imported because the metadata names it."
        ),
    )
    model_config = ConfigDict(extra="forbid")  # Prevent extra fields

    @model_validator(mode="before")
    @classmethod
    def _split_runtime_args(cls, data: Any) -> Any:  # noqa: ANN401
        """Move runtime-only DataLoader arguments out of ``params`` (a collate_fn is kept by name).

        Applies to configs built from a live DataLoader and to metadata unpickled from an older
        LeakPro, whose params still hold ``collate_fn=default_collate``, a generator, etc.
        """
        if not isinstance(data, Mapping) or not isinstance(data.get("params"), Mapping):
            return data
        data, params = dict(data), dict(data["params"])
        collate_ref = callable_reference(params.pop("collate_fn", None))
        if collate_ref is not None and data.get("collate_fn") is None:
            data["collate_fn"] = collate_ref
        for name in RUNTIME_ONLY_DATALOADER_ARGS[1:]:
            value = params.pop(name, None)
            if value is not None:
                logger.warning(f"DataLoader {name}={value!r} cannot be stored in JSON metadata and is not recorded; "
                               "loaders rebuilt from the metadata use the PyTorch default.")
        data["params"] = params
        return data

class EvalModelConfig(BaseModel):
    """Schema for evaluation model parameters."""

    model_class: str = Field(..., description="Class name of the model")
    module_path: str = Field(..., description="Path to the model module")
    eval_folder: str = Field(..., description="Directory where evaluation model data is stored")

class ReconstructionConfig(BaseModel):
    """Configuration for reconstruction attacks."""

    batch_size: int = Field(32, description="Batch size used during reconstruction")
    num_class_samples: int = Field(1, description="Number of samples to generate for each class")
    num_audited_classes: int = Field(100, description="Number of classes to audit")
    metrics: Dict[str, Any] = Field(default_factory=dict)
    eval_model: Optional[EvalModelConfig] = Field(None, description="Evaluation model configuration")

    model_config = ConfigDict(extra="forbid")  # Prevent extra fields

class AuditConfig(BaseModel):
    """Configuration for the audit process."""

    random_seed: int = Field(default=42, ge=0, le=MAX_SEED, description="Random seed for reproducibility")
    attack_type: Literal["mia", "gia", "minv", "synthetic"] = Field(..., description="Type of attack: must be one of ['mia', 'gia', 'minv', 'synthetic]")  # noqa: E501
    attack_list: List[Dict[str, Any]] = Field(..., min_length=1, description="Must have at least one attack")
    hyper_param_search: bool = Field(default=False, description="Whether to perform hyperparameter search")
    data_modality: Literal["image", "tabular", "text", "graph", "timeseries", "ehr"] = Field(..., description="Type of data modality: must be one of ['image', 'tabular', 'text', 'graph', 'timeseries', 'ehr']")  # noqa: E501
    output_dir: str = Field(..., description="Output directory for audit results")

    reconstruction: Optional[ReconstructionConfig] = Field(None, description="Reconstruction attack configuration")

    # turn some of the fields to lowercase
    @field_validator("attack_type", "data_modality", "attack_list", mode="before")
    @classmethod
    def lowercase_attack_type(cls, v: str) -> str:
        """Convert attack type to lowercase."""
        return v.lower() if isinstance(v, str) else v

    model_config = ConfigDict(extra="forbid")  # Prevent extra fields

class TargetConfig(BaseModel):
    """Configuration for the target model."""

    module_path: Annotated[str, Field(pattern=r".*\.py$", description="Path to the target model module")]
    model_class: str = Field(..., description="Class name of the model")
    target_folder: str = Field(..., description="Directory where target model data is stored")
    data_path: str = Field(..., description="Path to dataset file")
    dpsgd_path: Optional[str] = Field(default=None, description="Path to the DP-SGD config JSON (dpsgd_config.json)")
    # TODO: Change data_path description to be more descriptive, i.e path to target (or private) dataset.

    # MINV-specific field - optional
    public_data_path: Optional[str] = Field(None, description="Path to the public dataset used for model inversion")

    model_config = ConfigDict(extra="forbid")  # Prevent extra fields

class ShadowModelConfig(BaseModel):
    """Configuration for the Shadow models."""

    model_class: Optional[str] = Field(
        default=None,
        description=(
            "Class name of the shadow model. Defaults to the target model class. "
            "If set without module_path, the class is imported from the target model module path."
        ),
    )
    module_path: Optional[str] = Field(
        default=None,
        description="Path to the shadow model module. Defaults to the target model module path.",
    )
    init_params: Optional[Dict[str, Any]] = Field(default=None, description="Model initialization parameters")
    optimizer: Optional[OptimizerConfig] = Field(default=None, description="Optimizer configuration")
    criterion: Optional[LossConfig] = Field(default=None, description="Loss function configuration")
    batch_size: Optional[int] = Field(default=None, ge=1, description="Batch size used during training")
    epochs: Optional[int] = Field(default=None, ge=1, description="Number of training epochs")
    sampling_method: str = Field(
        default="balanced",
        description="Method for sampling shadow model training data: 'balanced' or 'random'"
    )

    model_config = ConfigDict(extra="forbid")  # Prevent extra fields

class DistillationModelConfig(BaseModel):
    """Configuration for the distillation models."""

    pass  # Add fields when necessary


class LeakProConfig(BaseModel):
    """Configuration for the LeakPro framework."""

    audit: AuditConfig
    target: Optional[TargetConfig] = Field(
        default=None,
        description="Target model configuration. Required for mia/gia/minv; synthetic-data audits target a dataset.",
    )
    shadow_model: Optional[ShadowModelConfig] = Field(None, description="Shadow model config")
    distillation_model: Optional[DistillationModelConfig] = Field(None, description="Distillation model config")
    # Deployment context for risk assessment, not an audit parameter, hence top level. Declaring it
    # does not trigger anything: assessment is an explicit assess_risk() call on the audit results.
    use_case: Optional[UseCaseProfile] = Field(None, description="Use-case profile for risk assessment")
    model_config = ConfigDict(extra="forbid")  # Prevent extra fields

    @model_validator(mode="after")
    def _require_target_for_model_attacks(self) -> "LeakProConfig":
        """Reject model-based audits that omit their target model."""
        if self.audit.attack_type in ("mia", "gia", "minv") and self.target is None:
            raise ValueError(
                f"'target' is required when attack_type is '{self.audit.attack_type}'; "
                "synthetic-data audits may omit it."
            )
        return self


class EvalOutput(JsonStoredModel):
    """Output of the evaluation procedure."""

    accuracy: float = Field(..., ge=0, le=1, description="Accuracy of the model")
    loss: float = Field(..., description="Loss of the model")
    extra: JsonDict = Field(default_factory=dict, description="Additional evaluation metrics")

    model_config = ConfigDict(extra="forbid")  # Prevent extra fields


class TrainingOutput(BaseModel):
    """Output of the training procedure."""

    model: Module
    metrics: EvalOutput = Field(..., description="Evaluation metrics")

    # Validate that the model is an instance of torch.nn.Module
    @field_validator("model", mode="before")
    @classmethod
    def validate_model(cls, v:Module) -> Module:
        """Validate that the model is an instance of torch.nn.Module."""
        if not isinstance(v, Module):
            raise ValueError("model must be an instance of torch.nn.Module")
        return v

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")


class MIAMetaDataSchema(JsonStoredModel):
    """Schema for training metadata."""

    train_indices: List[int] = Field(..., min_length=1, description="Indices of training samples")
    test_indices: List[int] = Field(..., min_length=1, description="Indices of testing samples")
    num_train: int = Field(ge=0, description="Number of training samples")
    init_params: JsonDict = Field(default_factory=dict, description="Model initialization parameters")
    optimizer: OptimizerConfig = Field(..., description="Optimizer configuration")
    criterion: LossConfig = Field(..., description="Loss function configuration")
    data_loader: DataLoaderConfig = Field(..., description="DataLoader configuration")
    epochs: int = Field(ge=1, description="Number of training epochs")
    train_result: EvalOutput = Field(..., description="Final evaluation during training")
    test_result: EvalOutput = Field(..., description="Evaluation output for the test set")
    dataset: str = Field(..., description="Dataset name")

    model_config = ConfigDict(from_attributes=True, extra="forbid")  # Prevent extra fields

class ShadowModelTrainingSchema(JsonStoredModel):
    """Schema for Shadow model metadata storage."""

    init_params: JsonDict = Field(..., description="Model initialization parameters")
    train_indices: List[int] = Field(..., description="Indices of training samples")
    num_train: int = Field(..., ge=0, description="Number of training samples")
    optimizer: str = Field(..., description="Optimizer name")
    optimizer_params: JsonDict = Field(default_factory=dict, description="Optimizer parameters")
    criterion: str = Field(..., description="Criterion (loss function) name")
    criterion_params: JsonDict = Field(default_factory=dict, description="Criterion parameters")
    epochs: int = Field(..., ge=1, description="Number of training epochs")
    batch_size: Optional[int] = Field(default=None, ge=1, description="Batch size used during training")
    train_result: EvalOutput = Field(..., description="Evaluation output for the training set")
    test_result: EvalOutput = Field(..., description="Evaluation output for the test set")
    model_class: str = Field(..., description="Model class name")
    model_module_path: Optional[str] = Field(default=None, description="Path to the model module")
    target_model_hash: str = Field(..., description="Hash of target model")
    population_hash: Optional[str] = Field(default=None, description="Hash of train/test index split")

    model_config = ConfigDict(extra="forbid")  # Prevent extra fields

class DistillationModelTrainingSchema(JsonStoredModel):
    """Schema for metadata storage for distillation."""

    init_params: JsonDict = Field(..., description="Model initialization parameters")
    train_indices: List[int] = Field(..., description="Indices of training samples used for distillation")
    num_train: int = Field(..., ge=0, description="Number of training samples used for distillation")
    optimizer: str = Field(..., description="Optimizer name")
    epochs: int = Field(..., ge=1, description="Number of training epochs")
    label_only: bool = Field(..., description="Whether the distillation process is label-only")

    model_config = ConfigDict(extra="forbid")  # Prevent extra fields

class KnobConfig(BaseModel):
    """One searched hyperparameter of a privacy-utility optimization."""

    name: str = Field(..., description="Config key the value is emitted under (e.g. noise_multiplier)")
    low: float = Field(..., description="Lower bound (inclusive)")
    high: float = Field(..., description="Upper bound (inclusive)")
    log_scale: bool = Field(default=False, description="Search on a log scale (bounds must be > 0)")
    integer: bool = Field(default=False, description="Suggest integer values")

    model_config = ConfigDict(extra="forbid")  # Prevent extra fields


class UtilityMetricConfig(BaseModel):
    """Utility metric and 'did it learn' gate for a privacy-utility optimization.

    ``gate`` is a floor on the utility: a configuration at or below it is pruned
    (the attack is skipped and the point can never sit on the frontier). When
    ``gate`` is None the metric's chance level is used — 0.5 for AUC,
    1/num_classes for accuracy and balanced accuracy. Plain accuracy's chance
    level is only meaningful on class-balanced data; prefer balanced_accuracy or
    auc for imbalanced tasks.
    """

    metric: Literal["accuracy", "balanced_accuracy", "auc"] = Field(
        default="accuracy", description="Utility metric computed on the held-out test split")
    gate: Optional[float] = Field(
        default=None, description="Utility floor below which the attack is skipped; None = the metric's chance level")

    model_config = ConfigDict(extra="forbid")  # Prevent extra fields


class PopulationSplitConfig(BaseModel):
    """Population and audit-split sizes for a privacy-utility optimization."""

    pop_size: int = Field(..., ge=1, description="Total population size available to the audit")
    n_target: int = Field(..., ge=1, description="Target training-set size (audit members)")
    n_test: int = Field(..., ge=1, description="Held-out size (audit nonmembers and utility evaluation)")

    model_config = ConfigDict(extra="forbid")  # Prevent extra fields


class PrivacyUtilityConfig(BaseModel):
    """User configuration of a privacy-utility optimization run.

    Settings of the outer optimization loop: the search space, budget, privacy
    accounting, utility metric, and the RMIA attack block. Per-trial audit
    configs (audit.yaml) are generated by the run and are not user input.
    """

    n_trials: int = Field(..., ge=1, description="Total configurations to evaluate (finished trials count on resume)")
    seed: int = Field(default=0, description="Run seed: sampler, splits, and derived audit seeds")
    proxy_fpr: float = Field(default=0.01, gt=0.0, lt=1.0,
                             description="FPR level the loop minimizes TPR at (one of 0.0001, 0.001, 0.01, 0.1)")
    delta: float = Field(default=1e-5, gt=0.0, lt=1.0,
                         description="DP delta used for epsilon accounting; choose well below 1/n_target")
    accountant: Literal["prv", "rdp"] = Field(
        default="prv",
        description="Opacus privacy accountant; PRV is tighter than RDP, so epsilons from different accountants "
                    "are not comparable and the choice is recorded with every reported epsilon. GDP is not "
                    "offered: Opacus's GDP accountant is experimental and can underestimate epsilon")
    epochs: int = Field(default=15, ge=1,
                        description="Training epochs (fixed unless 'epochs' is listed as a knob)")
    output_dir: str = Field(..., description="Output directory (study.db, per-config artifacts)")
    knobs: List[KnobConfig] = Field(..., min_length=1, description="Searched hyperparameters")
    fixed: Dict[str, float] = Field(default_factory=dict, description="Knobs pinned to constants")
    utility: UtilityMetricConfig = Field(default_factory=UtilityMetricConfig, description="Utility metric and gate")
    rmia: Dict[str, Any] = Field(
        default_factory=lambda: {"num_shadow_models": 4, "training_data_fraction": 0.5, "online": False},
        description="RMIA attack config, passed verbatim into each generated audit.yaml")
    splits: PopulationSplitConfig = Field(..., description="Population and audit-split sizes")

    model_config = ConfigDict(extra="forbid")  # Prevent extra fields


class OptunaConfig(BaseModel):
    """Configuration for the Optuna hyperparameter search."""

    seed: int = Field(default=1234,
                      description="Random seed for reproducibility")
    n_trials: int = Field(default=100,
                          description="Number of trials to find the optimal hyperparameters")
    check_interval: int = Field(default=3000,
                          description="Interval of steps between checks")
    direction: Literal["maximize", "minimize"] = Field("maximize",
                                                       description="Direction of the optimization, minimize or maximize")
    pruner: optuna.pruners.BasePruner = Field(default=optuna.pruners.MedianPruner(n_warmup_steps=5),
                                              description="Number of steps before pruning of experiments will be available")
    objective: Callable[[Any], float] = Field(lambda x: x, description="Objective function to optimize")

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")  # Prevent extra fields

class MIAResultSchema(BaseModel):
    """Schema for the MIA attack results."""

    result_name: str = Field(..., description="Name of the result")
    result_type: str = Field(..., description="Type of the result")
    id: str = Field(..., description="Unique identifier for the result")
    tpr: Union[List[float], None] = Field(..., description="True positive rate")
    fpr: Union[List[float], None] = Field(..., description="False positive rate")
    roc_auc: Union[float, None] = Field(..., description="Area under the ROC curve")
    accuracy: Union[List[float], float] = Field(..., description="Attack accuracy")
    fixed_fpr: Union[Dict[str, float], None] = Field(..., description="Fixed FPR values")
    signal_values: Union[List[float], None] = Field(..., description="Signal values")
    true_labels: List[int] = Field(..., description="True labels")
    config: Dict[str, Any] = Field(..., description="Configuration of the attack")
    tp: Union[ArrayOrScalar, None] = Field(None, description="TP alues")
    fp: Union[ArrayOrScalar, None] = Field(None, description="FP values")
    tn: Union[ArrayOrScalar, None] = Field(None, description="TN values")
    fn: Union[ArrayOrScalar, None] = Field(None, description="FN values")
    bootstrap: Optional[Dict[str, Any]] = Field(
        None, description="Optional bootstrap mean/CI for roc_auc and the fixed-FPR table (see MIAResult.bootstrap_metrics)"
    )

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")  # Prevent extra fields

    @field_validator("result_name", "id")
    @classmethod
    def _safe_name(cls, value: str, info: Any) -> str:  # noqa: ANN401
        """Names and ids become directory names and LaTeX text: one safe path component only."""
        return safe_component(value, info.field_name)

class MinvResultSchema(BaseModel):
    """Schema for the Minv attack results."""

    name: str = Field(..., description="Name of the result")
    id: str = Field(..., description="Unique identifier for the result")
    config: Dict[str, Any] = Field(..., description="Configuration of the attack")
    metrics: Dict[str, Any] = Field(..., description="Reconstruction metrics")

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")  # Prevent extra fields

    @field_validator("name", "id")
    @classmethod
    def _safe_name(cls, value: str, info: Any) -> str:  # noqa: ANN401
        """Names and ids become directory names and LaTeX text: one safe path component only."""
        return safe_component(value, info.field_name)
