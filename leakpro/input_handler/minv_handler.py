#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Parent class for user inputs."""

import inspect
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from leakpro.input_handler.user_imports import get_class_from_module, import_module_from_file
from leakpro.schemas import LossConfig, MIAMetaDataSchema
from leakpro.utils.import_helper import Self
from leakpro.utils.logger import logger
from leakpro.utils.safe_io import (
    PopulationDataset,
    check_legacy_sibling,
    load_json,
    load_population,
    load_state_dict,
)

#: Files read from a model folder (``target.target_folder`` or an evaluation-model folder).
MODEL_WEIGHTS_FILE = "target_model.pt"
MODEL_METADATA_FILE = "model_metadata.json"


class MINVHandler:
    """Parent class for user inputs."""

    def __init__(self:Self, configs: dict) -> None:
        self.configs = configs
        self._load_model_class()
        self._load_target_metadata()
        self._load_trained_target_model()
        self._load_public_data()
        self._load_private_data()
        self._load_criterion()

    @staticmethod
    def _load_dataset(path: str, role: str) -> PopulationDataset:
        """Load a population ``.npz`` (see :mod:`leakpro.utils.safe_io`) as a tensor dataset."""
        try:
            dataset = PopulationDataset.from_population(load_population(path))
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Could not find the {role} data at {path}") from e
        logger.info(f"Loaded {role} data from {path}")
        return dataset

    def _load_public_data(self) -> None:
        """Load the public dataset."""
        self.public_dataset = self._load_dataset(self.configs.target.public_data_path, "public")

    def _load_private_data(self) -> None:
        """Load the private dataset."""
        self.private_dataset = self._load_dataset(self.configs.target.data_path, "private")

    def _load_model_class(self:Self) -> None:
        """Get the model class blueprint from the target module."""
        model_class = self.configs.target.model_class
        if model_class is None:
            raise ValueError("model_class not found in configs.")

        module_path=self.configs.target.module_path
        if module_path is None:
            raise ValueError("module_path not found in configs.")

        try:
            target_module = import_module_from_file(module_path)
            self.target_model_blueprint = get_class_from_module(target_module, model_class)
            logger.info(f"Target model blueprint created from {model_class} in {module_path}.")
        except Exception as e:
            raise ValueError(f"Failed to create the target model blueprint from {model_class} in {module_path}") from e


    @staticmethod
    def _load_metadata(model_folder: str, role: str) -> MIAMetaDataSchema:
        metadata_path = Path(model_folder) / MODEL_METADATA_FILE
        check_legacy_sibling(metadata_path, "model_metadata.pkl")
        try:
            return load_json(metadata_path, MIAMetaDataSchema)
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Could not find the {role} model metadata at {metadata_path}") from e

    @staticmethod
    def _load_weights(model: nn.Module, model_folder: str, role: str) -> None:
        model_path = Path(model_folder) / MODEL_WEIGHTS_FILE
        check_legacy_sibling(model_path, "target_model.pkl")
        try:
            model.load_state_dict(load_state_dict(model_path))
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Could not find the trained {role} model at {model_path}") from e

    def _load_target_metadata(self:Self) -> None:
        """Get the target model metadata from ``model_metadata.json``."""
        target_folder = self.configs.target.target_folder
        if target_folder is None:
            raise ValueError("Trained model metadata path not found in configs.")
        self.target_model_metadata_path = str(Path(target_folder) / MODEL_METADATA_FILE)
        self.target_model_metadata = self._load_metadata(target_folder, "target")
        self.train_indices = self.target_model_metadata.train_indices
        self.test_indices = self.target_model_metadata.test_indices
        logger.info(f"Loaded target model metadata from {self.target_model_metadata_path}")

    def _load_trained_target_model(self:Self) -> None:
        """Get the trained target model from ``target_model.pt``."""
        model_path = self.configs.target.target_folder
        if model_path is None:
            raise ValueError("Trained model path not found in configs.")
        self.model_path = str(Path(model_path) / MODEL_WEIGHTS_FILE)
        self.target_model = self.target_model_blueprint(**self.target_model_metadata.init_params)
        self._load_weights(self.target_model, model_path, "target")
        logger.info(f"Loaded target model from {model_path}")

    def load_model_from_config(
        self: Self,
        module_path: str,
        model_class: str,
        model_folder: str,
        role: str = "model",
    ) -> nn.Module:
        """Load a trained model and metadata from an explicit model config."""
        if model_class is None:
            raise ValueError(f"{role} model_class not found in configs.")
        if module_path is None:
            raise ValueError(f"{role} module_path not found in configs.")
        if model_folder is None:
            raise ValueError(f"{role} model folder not found in configs.")

        try:
            model_module = import_module_from_file(module_path)
            model_blueprint = get_class_from_module(model_module, model_class)
            logger.info(f"{role.capitalize()} model blueprint created from {model_class} in {module_path}.")
        except Exception as e:
            raise ValueError(f"Failed to create the {role} model blueprint from {model_class} in {module_path}") from e

        model_metadata = self._load_metadata(model_folder, role)
        model = model_blueprint(**model_metadata.init_params)
        self._load_weights(model, model_folder, role)

        logger.info(f"Loaded {role} model from {model_folder}")
        return model

    def get_public_dataloader(self:Self, batch_size: int) -> DataLoader:
        """Return the public dataset dataloader."""
        return DataLoader(self.public_dataset, batch_size = batch_size, shuffle=False)

    def get_private_dataloader(self:Self, batch_size: int) -> DataLoader:
        """Return the private dataset dataloader."""
        return DataLoader(self.private_dataset, batch_size = batch_size, shuffle=False)

    def get_num_classes(self:Self) -> int:
        """Return the number of classes in the target model."""
        if hasattr(self.private_dataset, "y"):
            return int(torch.unique(self.private_dataset.y).shape[0])
        if hasattr(self.private_dataset, "targets"):
            return int(torch.unique(torch.as_tensor(self.private_dataset.targets)).shape[0])
        if hasattr(self.target_model, "num_classes"):
            return int(self.target_model.num_classes)
        init_num_classes = self.target_model_metadata.init_params.get("num_classes")
        if init_num_classes is not None:
            return int(init_num_classes)
        raise ValueError(
            "Could not infer number of classes from private dataset or target model metadata."
        )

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

        # Retrieve only valid __init__ parameters
        valid_params = inspect.signature(loss_cls.__init__).parameters
        filtered_params = {k: v for k, v in criterion_config.params.items() if k in valid_params}

        self._criterion = loss_cls(**filtered_params)  # Instantiate the loss function

    def get_criterion(self:Self) -> nn.modules.loss._Loss:
        """Get the criterion for the target model."""
        return self._criterion
