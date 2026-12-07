#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Handler for memorization extraction attacks.

Extraction only queries the target: it generates text and scores likelihoods. So unlike
:class:`~leakpro.input_handler.mia_handler.MIAHandler` there is no population split, no
criterion, no training and no evaluation. The handler provides:

* ``target_model``: built from ``target.module_path`` / ``target.model_class``. If
  ``target.target_folder`` holds ``model_metadata.json`` (and ``target_model.pt``), the model is
  rebuilt from its ``init_params`` and saved weights, as for MIA. Otherwise the class is
  instantiated without arguments, which suits a wrapper around an off-the-shelf checkpoint.
* ``tokenizer``: from the user handler's ``get_tokenizer(self)`` if it defines one, else
  ``transformers.AutoTokenizer`` on the model's ``pretrained_name_or_path``.

The model class and saved files are loaded with the helpers the other handlers use
(:func:`~leakpro.input_handler.user_imports.load_model_blueprint`, :mod:`leakpro.utils.safe_io`:
JSON metadata, weights with ``torch.load(weights_only=True)``, no pickle). Attacker inputs, such as the prefix pool of
conditional prompting, belong to the attack config, not to the target.
"""

import types
from pathlib import Path
from typing import Any, Optional

from leakpro.input_handler.mia_handler import TARGET_METADATA_FILE, TARGET_MODEL_FILE
from leakpro.input_handler.user_imports import load_model_blueprint
from leakpro.utils.import_helper import Self
from leakpro.utils.logger import logger
from leakpro.utils.safe_io import check_legacy_sibling, load_json, load_state_dict, normalize_param


class ExtractionHandler:
    """Target model and tokenizer for extraction attacks.

    Args:
    ----
        configs: The validated LeakPro config.
        user_input_handler: The user's handler class. Only an optional ``get_tokenizer`` is used.

    """

    def __init__(self: Self, configs: Any, user_input_handler: Optional[type] = None) -> None:  # noqa: ANN401
        self.configs = configs
        self._user_handler = user_input_handler
        self._tokenizer = None
        self.target_model_blueprint = load_model_blueprint(configs.target.module_path, configs.target.model_class)
        self._load_target_model()

    def _load_target_model(self: Self) -> None:
        folder = Path(self.configs.target.target_folder)
        metadata_path = folder / TARGET_METADATA_FILE
        weights_path = folder / TARGET_MODEL_FILE
        check_legacy_sibling(metadata_path, "model_metadata.pkl")
        check_legacy_sibling(weights_path, "target_model.pkl")
        if metadata_path.exists():
            metadata = load_json(metadata_path)
            init_params = normalize_param(metadata.get("init_params") or {}, "init_params")
            self.target_model = self.target_model_blueprint(**init_params)
            if weights_path.exists():
                self.target_model.load_state_dict(load_state_dict(weights_path))
            logger.info(f"Loaded target model from {folder}")
        else:
            self.target_model = self.target_model_blueprint()
            logger.info(f"No {TARGET_METADATA_FILE} in {folder}; instantiated {type(self.target_model).__name__}() as is")
        self.target_model.eval()

    @property
    def tokenizer(self: Self) -> Any:  # noqa: ANN401
        """The target's tokenizer (loaded on first use)."""
        if self._tokenizer is None:
            get_tokenizer = getattr(self._user_handler, "get_tokenizer", None)
            if callable(get_tokenizer):
                self._tokenizer = types.MethodType(get_tokenizer, self)()
            else:
                name = getattr(self.target_model, "pretrained_name_or_path", None)
                if name is None:
                    raise ValueError(
                        "Cannot find a tokenizer: define get_tokenizer(self) on the input handler, or give the "
                        "target model a `pretrained_name_or_path` attribute."
                    )
                from transformers import AutoTokenizer  # noqa: PLC0415
                self._tokenizer = AutoTokenizer.from_pretrained(name)
        return self._tokenizer
