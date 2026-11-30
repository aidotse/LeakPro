#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Utility functions for converting PyTorch objects to LeakPro schemas."""

import inspect

from torch.nn import Module
from torch.optim import Optimizer
from torch.utils.data import DataLoader, RandomSampler

from leakpro.schemas import DataLoaderConfig, LossConfig, OptimizerConfig
from leakpro.utils.import_helper import Union
from leakpro.utils.logger import logger


def _filter_metadata_to_use_init_params(cls_name:Union[Optimizer, Module], metadata_params: dict) -> dict:
    """Filter the optimizer config to only include parameters that are valid for the provided class."""
    valid_params = inspect.signature(cls_name.__init__).parameters
    return {k: v for k, v in metadata_params.items() if k in valid_params}

def loss_to_config(loss_fn: Module) -> LossConfig:
    """Convert a PyTorch loss function to a LossConfig instance."""

    loss_name = loss_fn.__class__.__name__.lower()  # Convert class name to lowercase
    params = {k: getattr(loss_fn, k) for k in vars(loss_fn) if not k.startswith("_")}

    params = _filter_metadata_to_use_init_params(loss_fn.__class__, params)

    return LossConfig(name=loss_name, params=params)

def optimizer_to_config(optimizer: Optimizer) -> OptimizerConfig:
    """Convert a PyTorch optimizer to an OptimizerConfig instance."""

    optimizer_name = optimizer.__class__.__name__.lower()
    params = {k: v for k, v in optimizer.defaults.items() if not k.startswith("_")}

    params = _filter_metadata_to_use_init_params(optimizer.__class__, params)

    return OptimizerConfig(name=optimizer_name, params=params)

def dataloader_to_config(dataloader: DataLoader) -> DataLoaderConfig:
    """Convert a PyTorch DataLoader to a DataLoaderConfig, excluding the dataset and samplers.

    Runtime-only arguments (generator, worker_init_fn, ...) are dropped by ``DataLoaderConfig``; a custom
    ``collate_fn`` is recorded by name and must be available at audit time (see ``DataLoaderConfig.collate_fn``).
    """

    # Exclude 'dataset' and 'batch_sampler' from stored parameters
    exclude_keys = {"dataset", "sampler", "batch_sampler"}
    init_signature = inspect.signature(DataLoader.__init__)  # Get constructor signature
    param_names = [name for name in list(init_signature.parameters.keys())[1:] if name not in exclude_keys]
    params = {name: getattr(dataloader, name) for name in param_names if hasattr(dataloader, name)}
    params["shuffle"] = isinstance(dataloader.sampler, RandomSampler) # this is stored in sampler so must be handled separately

    config = DataLoaderConfig(params=params)
    if config.collate_fn is not None:
        logger.info(f"Recorded custom collate_fn '{config.collate_fn}' by name. At audit time LeakPro uses your "
                    "input handler's collate_fn, or finds this function by name in your handler, dataset or "
                    "model module.")
    return config



def get_model_init_params(model: Module) -> dict:
    """Extracts the parameters that were passed to the __init__ method from an object instance."""

    # If model is a GradSampleModule (Opacus), unwrap it
    if hasattr(model, "_module"):
        model = model._module

    cls = model.__class__
    init_signature = inspect.signature(cls.__init__)  # Get constructor signature
    param_names = list(init_signature.parameters.keys())[1:]  # Skip 'self'

    # Extract only parameters that exist in instance attributes
    return {name: getattr(model, name) for name in param_names if hasattr(model, name)}


