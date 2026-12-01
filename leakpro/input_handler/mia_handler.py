#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Parent class for user inputs."""

import inspect
import sys
import types
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from leakpro.input_handler.abstract_input_handler import AbstractInputHandler
from leakpro.input_handler.user_imports import get_class_from_module, import_module_from_file
from leakpro.schemas import DataLoaderConfig, LossConfig, MIAMetaDataSchema, OptimizerConfig
from leakpro.utils.import_helper import Any, Self, Tuple
from leakpro.utils.logger import logger
from leakpro.utils.safe_io import check_legacy_sibling, load_json, load_population, load_state_dict, reject_legacy_pickle

#: Files LeakPro reads from ``target.target_folder``.
TARGET_MODEL_FILE = "target_model.pt"
TARGET_METADATA_FILE = "model_metadata.json"


def _fix_bn_inplace(model: torch.nn.Module) -> None:
    """Replace BatchNorm layers with GroupNorm in-place (no deepcopy-based clone needed)."""
    for name, module in list(model.named_children()):
        if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
            num_groups = min(32, module.num_features)
            gn = torch.nn.GroupNorm(num_groups, module.num_features,
                                    eps=module.eps, affine=module.affine)
            setattr(model, name, gn)
        else:
            _fix_bn_inplace(module)


class MIAHandler:
    """Parent class for user inputs."""

    def __init__(self:Self, configs: dict, user_input_handler:AbstractInputHandler,
                 training_handler:AbstractInputHandler = None) -> None:
        self.configs = configs
        # training_handler provides train() and eval(); falls back to user_input_handler
        _training = training_handler if training_handler is not None else user_input_handler
        # UserDataset always comes from the data handler (user_input_handler). It is needed before the
        # population is loaded, because the population is rebuilt with it.
        self.UserDataset = user_input_handler.UserDataset
        self._load_model_class()
        self._load_target_metadata()
        self._load_trained_target_model()
        self._load_population()
        self._load_criterion()
        self._load_dataloader_params(user_input_handler, _training)

        # Attach methods defined in AbstractInputHandler from the training handler
        for name, _ in inspect.getmembers(AbstractInputHandler, predicate=inspect.isfunction):
            if hasattr(_training, name) and not name.startswith("__"):
                attr = getattr(_training, name)
                if callable(attr):
                    attr = types.MethodType(attr, self)
                setattr(self, name, attr)

    def _load_population(self:Self) -> None:
        """Load the population ``.npz`` and rebuild it with the data handler's ``UserDataset``.

        The file holds only arrays and JSON (see :mod:`leakpro.utils.safe_io`), so loading it cannot run
        code. Old pickled populations (``.pkl``) are refused with a pointer to the migration instructions.
        """
        data_path = self.configs.target.data_path
        reject_legacy_pickle(data_path, expected="a LeakPro population .npz (see leakpro.utils.safe_io.save_population)")
        try:
            population = load_population(data_path)
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Could not find the population dataset at {data_path}") from e
        # Check the stored params against the constructor first, so that a TypeError raised inside the
        # user's own UserDataset.__init__ is not misreported as a params mismatch.
        try:
            signature = inspect.signature(self.UserDataset)
        except (TypeError, ValueError):  # no introspectable signature: let the constructor decide
            signature = None
        if signature is not None:
            try:
                signature.bind(population.data, population.targets, **population.params)
            except TypeError as e:
                raise TypeError(
                    f"Could not rebuild the population from '{data_path}' with {self.UserDataset.__qualname__}: "
                    f"the stored params {sorted(population.params)} do not match its constructor. Re-save the "
                    f"population with save_population(path, data, targets, **params) using the params your "
                    f"UserDataset takes. Original error: {e}"
                ) from e
        self.population = self.UserDataset(population.data, population.targets, **population.params)
        self.population_size = len(self.population)
        if not self._is_indexable(self.population):
            raise ValueError("Population dataset is not indexable.")
        logger.info(f"Loaded population dataset from {data_path}")

    def _load_model_class(self:Self) -> None:
        """Get the model class blueprint from the target module."""
        model_class=self.configs.target.model_class
        if model_class is None:
            raise ValueError("model_class not found in configs.")

        module_path=self.configs.target.module_path
        if module_path is None:
            raise ValueError("module_path not found in configs.")

        try:
            target_module = import_module_from_file(module_path)
            self.target_module = target_module
            self.target_model_blueprint = get_class_from_module(target_module, model_class)
            logger.info(f"Target model blueprint created from {model_class} in {module_path}.")
        except Exception as e:
            raise ValueError(f"Failed to create the target model blueprint from {model_class} in {module_path}") from e


    def _load_target_metadata(self:Self) -> None:
        """Get the target model metadata from ``model_metadata.json``."""
        target_folder = self.configs.target.target_folder
        if target_folder is None:
            raise ValueError("Trained model metadata path not found in configs.")
        self.target_model_metadata_path = str(Path(target_folder) / TARGET_METADATA_FILE)
        check_legacy_sibling(self.target_model_metadata_path, "model_metadata.pkl")
        try:
            self.target_model_metadata = load_json(self.target_model_metadata_path, MIAMetaDataSchema)
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Could not find the target model metadata at {self.target_model_metadata_path}") from e
        self.train_indices = self.target_model_metadata.train_indices
        self.test_indices = self.target_model_metadata.test_indices
        logger.info(f"Loaded target model metadata from {self.target_model_metadata_path}")

    def _load_trained_target_model(self:Self) -> None:
        """Get the trained target model from ``target_model.pt`` (a state dict, loaded with ``weights_only=True``)."""
        model_path = self.configs.target.target_folder
        if model_path is None:
            raise ValueError("Trained model path not found in configs.")
        self.model_path = str(Path(model_path) / TARGET_MODEL_FILE)
        check_legacy_sibling(self.model_path, "target_model.pkl")
        init_params = self.target_model_metadata.init_params
        try:
            state_dict = load_state_dict(self.model_path)
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Could not find the trained target model at {self.model_path}") from e
        self.target_model = self.target_model_blueprint(**init_params)
        try:
            self.target_model.load_state_dict(state_dict)
        except RuntimeError:
            # State dict may come from a DP-SGD run where BatchNorm was replaced by GroupNorm.
            # Use in-place BN→GN replacement to avoid the deepcopy-based clone in ModuleValidator.fix().
            _fix_bn_inplace(self.target_model)
            self.target_model.load_state_dict(state_dict)
            logger.info("Applied BN→GN fix to match DP-SGD state dict")
        logger.info(f"Loaded target model from {model_path}")

    def _load_criterion(self:Self) -> None:
        """Get the criterion for the target model."""

        criterion_config = self.target_model_metadata.criterion
        if not isinstance(criterion_config, LossConfig):
            raise ValueError("Criterion is not a valid schema.")

        # create dict of losses as {name (lower-case): Class}
        loss_classes = {
            cls.__name__.lower(): cls for cls in vars(nn.modules.loss).values()
            if isinstance(cls, type) and issubclass(cls, nn.Module)
        }

        loss_cls = loss_classes.get(criterion_config.name.lower())  # Retrieve correct case-sensitive name
        if loss_cls is None:
            raise ValueError(f"Criterion {criterion_config.name} not found in torch.nn.modules.loss")

        # Overwrite with parameters that are relevant to the loss function
        self.target_model_metadata.criterion = LossConfig(name=criterion_config.name, params=criterion_config.params)

        self._criterion = loss_cls(**criterion_config.params)  # Instantiate the loss function

    def _load_dataloader_params(self:Self, *handlers: Any) -> None:
        dataloader_config = self.target_model_metadata.data_loader
        if not isinstance(dataloader_config, DataLoaderConfig):
            raise ValueError("Dataloader is not a valid schema.")
        self.dataloader_config = dataloader_config
        # An unresolvable custom collate is reported now but only raised when LeakPro builds a DataLoader
        # from the metadata: attacks that bring their own loaders (e.g. the LLM attacks) never need it.
        self._collate_error = None
        try:
            self.collate_fn = self._resolve_collate_fn(dataloader_config.collate_fn, handlers)
        except ValueError as e:
            self.collate_fn, self._collate_error = None, str(e)
            logger.warning(self._collate_error)

    @staticmethod
    def _handler_collate_fn(handler: Any, owner: Any) -> Optional[Callable]:  # noqa: ANN401
        """Return ``handler.collate_fn`` if defined, binding a plain method to ``owner`` like other handler methods."""
        if handler is None:
            return None
        static = inspect.getattr_static(handler, "collate_fn", None)
        if static is None:
            return None
        if isinstance(static, staticmethod):
            return static.__func__
        if isinstance(handler, type) and inspect.isfunction(static):
            return types.MethodType(static, owner)
        fn = handler.collate_fn
        return fn if callable(fn) else None

    def _resolve_collate_fn(self:Self, reference: Optional[str], handlers: tuple) -> Optional[Callable]:
        """Find the collate function for DataLoaders rebuilt from the metadata.

        1. A ``collate_fn`` defined on the input handler (or model handler) always wins.
        2. Otherwise, if the target was trained with a custom collate function (``reference`` is its
           ``'module:qualname'``), the function is looked up by qualname in the user's own, already
           imported modules: the handlers', the UserDataset's and the target model's. Metadata never
           causes an import, so a metadata file cannot point LeakPro at arbitrary code. A callable
           object (``'module:Class()'``) was built with arguments and is never looked up by name.
        3. If it cannot be found, raise: falling back to ``default_collate`` would fail later, or
           silently batch the data differently from training.
        """
        for handler in handlers:
            fn = self._handler_collate_fn(handler, self)
            if fn is not None:
                logger.info("Using collate_fn from the input handler for DataLoaders built by LeakPro.")
                return fn
        if reference is None:
            return None

        qualname = reference.rpartition(":")[2]
        owners = [h if isinstance(h, type) else type(h) for h in handlers if h is not None] + [self.UserDataset]
        modules = [sys.modules.get(getattr(o, "__module__", ""), None) for o in owners]
        modules.append(getattr(self, "target_module", None))
        is_instance = qualname.endswith("()")
        # Lambdas and nested functions cannot be found by name, and neither can a configured callable object.
        if "<" not in qualname and not is_instance:
            for module in dict.fromkeys(m for m in modules if m is not None):
                obj, parent = module, None
                for part in qualname.split("."):
                    parent, obj = obj, getattr(obj, part, None)
                    if obj is None or isinstance(obj, types.ModuleType):
                        obj = None  # never walk from the user's module into modules it imports (os.system)
                        break
                # A function looked up on a class is only usable without an instance if it is a staticmethod;
                # a bound method (dataset.collate) recorded by name resolves to the unbound function, which
                # would receive the batch as ``self``.
                if isinstance(parent, type) and obj is not None and not isinstance(
                        inspect.getattr_static(parent, qualname.rsplit(".", 1)[-1], None), staticmethod):
                    obj = None
                # Only a plain Python function under its own name, defined in the user's module itself: not a
                # builtin, not an alias, not a function the module merely imports (from subprocess import run),
                # and not a class (a callable-instance collate is recorded under its class name, and calling
                # the class would construct a new object rather than collate a batch).
                if (inspect.isfunction(obj) and obj.__qualname__ == qualname
                        and getattr(obj, "__module__", None) == module.__name__):
                    logger.info(f"Using collate_fn '{qualname}' from {module.__name__} (recorded as '{reference}').")
                    return obj

        raise ValueError(self._collate_not_found_message(reference))

    @staticmethod
    def _collate_not_found_message(reference: str) -> str:
        """Explain how to supply a collate that could not be resolved, matching how it was recorded."""
        qualname = reference.rpartition(":")[2]
        if qualname.endswith("()"):  # a configured callable object: building the class again from a batch breaks
            cls_name = qualname[:-2]
            advice = (f"it was a configured {cls_name} object, so give your input handler one built the same way, "
                      f"e.g. `collate_fn = {cls_name}(<the arguments used in training>)`, or a method "
                      "`def collate_fn(self, batch)` (self is LeakPro's handler, so self.population is available)")
        else:
            name = qualname if "<" not in qualname else "my_collate"
            advice = (f"give your input handler a collate_fn, e.g. `collate_fn = staticmethod({name})`, or define "
                      "the function under that name in your handler, dataset or model module")
        return (f"The target model was trained with a custom DataLoader collate_fn ('{reference}'), but LeakPro "
                f"cannot find it: {advice}. LeakPro does not import code named in metadata files.")

    #------------------------------------------------
    # Methods related to population dataset
    #------------------------------------------------
    def _validate_indices(self:Self, dataset_indices: np.ndarray) -> None:
        if self.population is None:
            raise ValueError("Population dataset is not loaded.")

        if len(dataset_indices) == 0:
            raise ValueError("Dataset indices are empty.")

        if len(dataset_indices) > self.population_size:
            raise ValueError("Dataset indices are greater than the population size.")

        if len(dataset_indices) != len(np.unique(dataset_indices)):
            raise ValueError("Dataset indices contain duplicates.")

        if not np.all(dataset_indices < len(self.population)):
            raise ValueError("Dataset indices contain values greater than the population size.")

        if not np.all(dataset_indices >= 0):
            raise ValueError("Dataset indices contain negative values.")

        if not np.all(np.isfinite(dataset_indices)):
            raise ValueError("Dataset indices contain non-finite values.")

        if not np.issubdtype(dataset_indices.dtype, np.integer):
            raise ValueError("Dataset indices are not integers.")

    def _is_indexable(self:Self, obj:Any) -> bool:
        """Check if an object is indexable using NumPy array indexing."""

        # Check for common indexable types
        if hasattr(obj, "__getitem__"):
            return True
        raise ValueError("Object is not indexable.")

    def get_dataset(self:Self, dataset_indices: np.ndarray, params:dict=None) -> np.ndarray:
        """Get the dataset from the population.

        Args:
        ----
            dataset_indices: Indices to select from the population.
            params: Optional parameters for the UserDataset. If None, uses
                    population's return_params() to preserve dataset-specific
                    settings (e.g., scaler, lookback for time series).

        Returns:
        -------
            A UserDataset instance with the selected data.

        """
        if isinstance(dataset_indices, np.ndarray) is False:
            dataset_indices = np.array(dataset_indices, ndmin=1)

        self._validate_indices(dataset_indices)

        data = self.population.data[dataset_indices]
        targets = self.population.targets[dataset_indices]

        # Use population's params if none provided (preserves dataset-specific settings)
        if params is None and hasattr(self.population, "return_params"):
            params = self.population.return_params()
        elif params is None:
            params = {}
        return self.UserDataset(data, targets, **params)

    def get_dataloader(self: Self,
                       dataset_indices: np.ndarray,
                       params:dict=None,
                       batch_size:int=None,
                       shuffle:bool=None) -> DataLoader:
        """Default implementation of the dataloader."""
        if getattr(self, "_collate_error", None):
            # Never fall back to default_collate for a target trained with a custom one: it either fails
            # later with an opaque error or batches the data differently from training.
            raise ValueError(self._collate_error)
        dataset = self.get_dataset(dataset_indices, params)

        # Get default parameters from stored config (batch size, shuffle, workers etc.)
        dataloader_params = self.dataloader_config.params.copy()
        if getattr(self, "collate_fn", None) is not None:
            dataloader_params["collate_fn"] = self.collate_fn

        if batch_size is not None:
            dataloader_params["batch_size"] = batch_size
        if shuffle is not None:
            dataloader_params["shuffle"] = shuffle

        # Use stored parameters to configure DataLoader
        return DataLoader(dataset=dataset, **dataloader_params)

    def get_labels(self:Self, dataset_indices: np.ndarray) -> np.ndarray:
        """Get the labels for given indices in the population."""
        dataloader = self.get_dataloader(dataset_indices, shuffle=False)
        # Initialize an empty list to store the labels
        all_labels = []

        # Iterate over the DataLoader to extract the labels
        for _, labels in dataloader:
            all_labels.append(labels.numpy())  # Convert labels from tensors to NumPy arrays

        return np.concatenate(all_labels)

    #------------------------------------------------
    # Methods related to target model
    #------------------------------------------------
    def get_target_replica(self:Self) -> Tuple[torch.nn.Module, nn.modules.loss._Loss, torch.optim.Optimizer]:
        """Get an instance of a model created from the target model."""
        init_params = self.target_model_metadata.init_params
        try:
            model_replica = self.target_model_blueprint(**init_params)
            # If the target model uses GroupNorm (DP-SGD trained), replicas must match
            if any(isinstance(m, torch.nn.GroupNorm) for m in self.target_model.modules()):
                _fix_bn_inplace(model_replica)
            return model_replica, self.get_criterion(), self.get_optimizer(model_replica)
        except Exception as e:
            raise ValueError("Failed to create an instance of the target model.") from e

    #------------------------------------------------
    # get-set methods
    #------------------------------------------------
    def get_target_model_blueprint(self:Self) -> torch.nn.Module:
        """Get the target model blueprint."""
        return self._target_model_blueprint

    def set_target_model_blueprint(self:Self, value:torch.nn.Module) -> None:
        """Set the target model blueprint."""
        self._target_model_blueprint = value


    def get_target_model(self:Self) -> torch.nn.Module:
        """Get the trained target model wrapped as PyTorchModel."""
        return self._target_model


    def set_target_model(self:Self, model:torch.nn.Module) -> None:
        """Set the trained target model."""
        self._target_model = model


    def get_target_model_metadata(self:Self) -> dict:
        """Get the metadata of the target model."""
        return self.target_model_metadata


    def set_target_model_metadata(self:Self, metadata:dict) -> None:
        """Set the metadata of the target model."""
        self.target_model_metadata = metadata

    def set_population_size(self:Self, size:int) -> None:
        """Set the size of the population."""
        self._population_size = size

    def get_population_size(self:Self) -> int:
        """Get the size of the population."""
        return self._population_size

    def get_train_indices(self:Self) -> np.ndarray:
        """Get the training indices of the target model."""
        return self.train_indices

    def get_test_indices(self:Self) -> np.ndarray:
        """Get the testing indices of the target model."""
        return self.test_indices

    def get_criterion(self:Self) -> nn.modules.loss._Loss:
        """Get the criterion for the target model."""
        return self._criterion

    def get_optimizer(self:Self, model:torch.nn.Module) -> None:
        """Get an instance of same optimizer as used in target model."""

        optimizer_config = self.target_model_metadata.optimizer
        if not isinstance(optimizer_config, OptimizerConfig):
            raise ValueError("Optimizer is not a valid schema.")

        # Get all optimizer class names from torch.optim both case sensitive and lower-case
        optimizer_classes = {
            cls.__name__.lower(): cls for cls in vars(optim).values()
            if isinstance(cls, type) and issubclass(cls, optim.Optimizer)
        }
        optimizer_cls = optimizer_classes.get(optimizer_config.name.lower())

        if optimizer_cls is None:
            raise ValueError(f"Optimizer {self.name} not found in torch.optim")

        # Get valid constructor argument names for given optimizer class
        valid_args = set(inspect.signature(optimizer_cls.__init__).parameters)

        # Filter params to only include valid ones
        filtered_params = {
            k: v for k, v in optimizer_config.params.items() if k in valid_args
        }

        return optimizer_cls(model.parameters(), **filtered_params)
