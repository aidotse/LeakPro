#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Main class for LeakPro."""

import inspect
import threading
import types
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import yaml
from torch.nn import Module
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from leakpro.attacks.attack_scheduler import AttackScheduler
from leakpro.input_handler.abstract_input_handler import AbstractInputHandler
from leakpro.input_handler.mia_handler import TARGET_METADATA_FILE, TARGET_MODEL_FILE, MIAHandler
from leakpro.input_handler.minv_handler import MINVHandler
from leakpro.input_handler.modality_extensions.image_extension import ImageAugmentor
from leakpro.reporting.report_handler import ReportHandler
from leakpro.schemas import EvalOutput, LeakProConfig, MIAMetaDataSchema, TrainingOutput
from leakpro.utils.conversion import dataloader_to_config, get_model_init_params, loss_to_config, optimizer_to_config
from leakpro.utils.import_helper import Any, Optional, Self, Union
from leakpro.utils.logger import add_file_handler, logger
from leakpro.utils.safe_io import save_json, save_state_dict

#: Held while attacks are created (which re-initialises the process-wide shadow/distillation model
#: handlers) and while an audit runs. Concurrent audits in one process would silently share those
#: handlers, their storage paths and models, so a second one fails instead of waiting.
_AUDIT_LOCK = threading.Lock()


@contextmanager
def _exclusive_audit() -> Iterator[None]:
    """Hold ``_AUDIT_LOCK`` for the block; raise ``RuntimeError`` at once if another audit holds it."""
    if not _AUDIT_LOCK.acquire(blocking=False):
        raise RuntimeError(
            "Another LeakPro audit is already running in this process. Audits share process-wide state; "
            "run them one after another or in separate processes."
        )
    try:
        yield
    finally:
        _AUDIT_LOCK.release()


def _shared_handlers_generation(attack_scheduler: AttackScheduler) -> Optional[int]:
    """Generation of the process-wide shadow/distillation model handlers, if this audit's attacks use them.

    ``None`` when they do not (GIA/MINV audits, MIA audits of attacks that need neither handler):
    such an audit is not affected when a later ``LeakPro`` object replaces the handlers.
    """
    factory = attack_scheduler.attack_factory
    if not hasattr(factory, "handlers_generation"):
        return None
    uses_handlers = any(getattr(attack, "requires_shadow_models", True)
                        or getattr(attack, "requires_distillation_models", True)
                        for attack in attack_scheduler.attacks)
    return factory.handlers_generation if uses_handlers else None


modality_extensions = {"tabular": None,
                       "image":ImageAugmentor,
                       "text":None,
                       "graph":None,
                       "timeseries":None,
                       "ehr":None}

class LeakPro:
    """Main class for LeakPro."""

    def __init__(self:Self, user_input_handler:AbstractInputHandler, configs_path:str,
                 model_handler:AbstractInputHandler = None) -> None:
        """Initialize LeakPro.

        Args:
        ----
            user_input_handler (AbstractInputHandler): Data handler — provides UserDataset.
                When model_handler is None, also provides train() and eval().
            configs_path (str): The path to the configuration file.
            model_handler (AbstractInputHandler, optional): Model handler — provides train()
                and eval(). If None, user_input_handler is used for everything.

        """

        assert issubclass(user_input_handler, AbstractInputHandler), "handler must be a subclass of AbstractInputHandler"
        if model_handler is not None:
            assert issubclass(model_handler, AbstractInputHandler), "model_handler must be a subclass of AbstractInputHandler"

        # Read configs from path and ensure it adheres to the schema
        try:
            with open(configs_path, "rb") as f:
                configs = yaml.safe_load(f)
                configs = LeakProConfig(**configs)
        except FileNotFoundError as e:
            raise FileNotFoundError(f"File {configs_path} not found") from e

        # Deployment context for risk assessment, when declared in the config. Nothing is computed
        # here: pass it to leakpro.risk.assess_risk together with the results of run_audit().
        self.use_case_profile = configs.use_case

        # Create report directory
        self.report_dir = f"{configs.audit.output_dir}/results"
        Path(self.report_dir).mkdir(parents=True, exist_ok=True)

        # Creating the attacks (re)initialises the process-wide shadow/distillation model handlers,
        # so it must not happen while another audit runs. The lock is taken before the log file
        # handler is attached, so a refused audit does not leave a handler on the shared logger.
        with _exclusive_audit():
            # Set folder for logger
            self._log_path = f"{configs.audit.output_dir}/{logger.name}.log"
            add_file_handler(logger, self._log_path)

            # Initialize handler and attack scheduler. Synthetic-data audits interrogate a dataset
            # rather than a trained model; their handler needs no train/eval wiring, so that path
            # is prepared separately.
            if configs.audit.attack_type == "synthetic":
                self.handler = self.setup_synthetic_handler(user_input_handler, configs)
            else:
                self.handler = self.setup_handler(user_input_handler, configs, model_handler)
            self.attack_scheduler = AttackScheduler(self.handler, output_dir=configs.audit.output_dir)
            self._handlers_generation = _shared_handlers_generation(self.attack_scheduler)

    def setup_handler(self:Self, user_input_handler:AbstractInputHandler, configs:dict,
                      model_handler:AbstractInputHandler = None) -> None:
        """Prepare the handler using dynamic composition to merge the user-input handler and modality extension.

        Args:
        ----
            user_input_handler (AbstractInputHandler): Data handler providing UserDataset.
            configs (dict): The configuration object.
            model_handler (AbstractInputHandler, optional): Model handler providing train/eval.
                Falls back to user_input_handler when None.

        """
        # Resolve which handler provides train/eval
        training_handler = model_handler if model_handler is not None else user_input_handler

        # Guard against data-only handlers being silently used for training
        source = "model_handler" if model_handler is not None else "user_input_handler"
        for method in ("train", "eval"):
            if getattr(training_handler, method, None) is getattr(AbstractInputHandler, method, None):
                raise ValueError(
                    f"{source} must implement {method}(). "
                    "Use role='model' and override train()/eval(), or pass a model_handler."
                )

        if configs.audit.attack_type == "mia":
            handler = MIAHandler(configs, user_input_handler, training_handler)

        elif configs.audit.attack_type == "minv":
            handler = MINVHandler(configs)

            # Attach train_gan method explicitly if it exists in user_input_handler
            if hasattr(user_input_handler, "train_gan"):
                handler.train_gan = types.MethodType(user_input_handler.train_gan, handler)

        else:
            raise ValueError(f"Unknown attack type: {configs.audit.attack_type}")

        # Attach methods defined in AbstractInputHandler from the training handler
        for name, _ in inspect.getmembers(AbstractInputHandler, predicate=inspect.isfunction):
            if hasattr(training_handler, name) and not name.startswith("__"):
                attr = getattr(training_handler, name)
                if callable(attr):
                    attr = types.MethodType(attr, handler)
                setattr(handler, name, attr)

        # Load extension class and initiate it using the handler (allows for two-way communication)
        modality_extension_instance = modality_extensions[configs.audit.data_modality]
        if modality_extension_instance is not None:
            handler.modality_extension = modality_extension_instance(handler)
        else:
            handler.modality_extension = None
        return handler

    @staticmethod
    def setup_synthetic_handler(user_input_handler: AbstractInputHandler, configs: dict) -> AbstractInputHandler:
        """Prepare the dataset-only handler that a synthetic-data audit runs through.

        Args:
        ----
            user_input_handler (AbstractInputHandler): Data handler providing the records.
            configs (dict): The configuration object.

        Returns:
        -------
            The handler with configs and modality extension attached.

        """
        handler = user_input_handler() if isinstance(user_input_handler, type) else user_input_handler
        handler.configs = configs
        extension_cls = modality_extensions[configs.audit.data_modality]
        handler.modality_extension = extension_cls(handler) if extension_cls is not None else None
        return handler

    @staticmethod
    def make_mia_metadata(train_result: TrainingOutput,
                          optimizer: Optimizer,
                          loss_fn: Module,
                          dataloader: DataLoader,
                          test_result: EvalOutput,
                          epochs: int,
                          train_indices:list,
                          test_indices:list,
                          dataset_name:str) -> MIAMetaDataSchema:
        """Create metadata for the MIA attack.

        Args:
        ----
            train_result (TrainingOutput): The result of the model evaluation on the training set
            optimizer (Optimizer): The optimizer used to train "model"
            loss_fn (Module): The loss function used to train "model"
            epochs (int): The number of epochs used to train the model
            dataloader (DataLoader): The dataloader used to train "model"
            test_result (EvalOutput): The result of the model evaluation on the test set
            train_indices (list[int]): The indices of the training set
            test_indices (list[int]): The indices of the test set
            dataset_name (str): The name of the dataset

        Returns:
        -------
            MIAMetaDataSchema: The metadata for the MIA attack

        """

        return MIAMetaDataSchema(
            init_params = get_model_init_params(train_result.model),
            optimizer = optimizer_to_config(optimizer),
            criterion = loss_to_config(loss_fn),
            data_loader = dataloader_to_config(dataloader),
            epochs = epochs,
            train_indices = train_indices,
            test_indices = test_indices,
            num_train = len(train_indices),
            dataset = dataset_name,
            train_result = train_result.metrics,
            test_result = test_result
        )

    @staticmethod
    def save_mia_metadata(metadata: MIAMetaDataSchema, folder: Union[str, Path]) -> Path:
        """Write target metadata to ``<folder>/model_metadata.json``, the file ``target.target_folder`` points at.

        Returns the path written. Metadata is plain JSON, so LeakPro reads it back without running code.
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / TARGET_METADATA_FILE
        save_json(metadata, path)
        return path

    @staticmethod
    def save_target_model(model: Module, folder: Union[str, Path]) -> Path:
        """Write ``model.state_dict()`` to ``<folder>/target_model.pt`` (loaded with ``torch.load(weights_only=True)``)."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / TARGET_MODEL_FILE
        save_state_dict(model.state_dict(), path)
        return path

    def run_audit(self:Self, create_pdf: bool = False, use_optuna: bool = False) -> list[Any]:
        """Run the audit.

        Audits share process-wide state (the shadow and distillation model handlers), so only one
        audit runs at a time in a process: a second concurrent call raises ``RuntimeError``, as
        does running an audit whose handlers were replaced by a ``LeakPro`` object created later.
        """
        with _exclusive_audit():
            if (self._handlers_generation is not None
                    and self.attack_scheduler.attack_factory.handlers_generation != self._handlers_generation):
                raise RuntimeError(
                    "Another LeakPro object was created after this one and replaced the shadow/distillation "
                    "model handlers this audit would use. Create the LeakPro object again right before "
                    "calling run_audit(), or run the audits in separate processes."
                )
            # A LeakPro object created after this one moved the log to its own file.
            add_file_handler(logger, self._log_path)
            audit_results = self.attack_scheduler.run_attacks(use_optuna=use_optuna)
            results = [entry["result_object"] for entry in audit_results]

            # EHR results include an HTML/text report with baselines and controls.
            from leakpro.attacks.ehr_attacks.ehr_result import write_engine_reports  # noqa: PLC0415

            try:
                paths = write_engine_reports(results, self.report_dir)
                if paths:
                    logger.info(f"EHR report written: {paths['html']}")
            except Exception as e:  # noqa: BLE001 - keep framework reporting independent
                logger.info(f"Could not write the EHR engine report: {e}")

            if create_pdf:
                logger.info("Creating PDF report")
                report_handler = ReportHandler(results=results, report_dir=self.report_dir)
                # Create the report by compiling the latex text
                report_handler.create_report()

        logger.info("Auditing completed")
        return results
