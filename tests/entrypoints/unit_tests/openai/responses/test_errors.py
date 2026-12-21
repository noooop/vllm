# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from http import HTTPStatus
from unittest.mock import MagicMock

import pytest

from vllm.entrypoints.generate.base.serving import GenerateBaseServing
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import (
    OpenAIModelRegistry,
    OpenAIServingModels,
)
from vllm.entrypoints.serve.exception_handling.error_response import (
    error_info,
    streaming_error_json,
)
from vllm.exceptions import GenerationError, RetryableRequestError, VLLMValidationError


@pytest.mark.asyncio
async def test_raise_if_error_raises_generation_error():
    """Test _raise_if_error raises GenerationError."""
    # create a minimal GenerateBaseServing instance
    mock_engine = MagicMock()
    mock_engine.model_config = MagicMock()
    mock_engine.model_config.max_model_len = 100
    mock_models = MagicMock()

    serving = GenerateBaseServing(
        engine_client=mock_engine,
        models=mock_models,
        request_logger=None,
    )

    # test that error finish_reason raises GenerationError
    with pytest.raises(GenerationError) as exc_info:
        serving._raise_if_error("error", "test-request-id")

    assert str(exc_info.value) == "Internal server error"
    assert exc_info.value.status_code == HTTPStatus.INTERNAL_SERVER_ERROR

    # test that other finish_reasons don't raise
    serving._raise_if_error("stop", "test-request-id")  # should not raise
    serving._raise_if_error("length", "test-request-id")  # should not raise
    serving._raise_if_error(None, "test-request-id")  # should not raise


@pytest.mark.parametrize(
    "exc,code,error_type",
    [
        (GenerationError(), 500, "InternalServerError"),
        (RetryableRequestError(), 503, "ServiceUnavailableError"),
    ],
)
def test_streaming_generation_error(exc, code, error_type):
    assert json.loads(streaming_error_json(exc)) == {
        "error": {"message": str(exc), "type": error_type, "code": code, "param": None}
    }


@pytest.mark.parametrize(
    "parameter",
    [
        "input",
        "previous_response_id",
        "lora_name",
        "encode_media_fragment",
        "suffix",
        "response_id",
    ],
)
def test_validation_parameter_does_not_select_error_type(parameter):
    info = error_info(VLLMValidationError("Invalid value", parameter=parameter))
    assert info.model_dump() == {
        "message": "Invalid value",
        "type": "BadRequestError",
        "param": parameter,
        "code": 400,
    }


@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize(
    "models_cls", [OpenAIServingModels, OpenAIModelRegistry], ids=["serve", "render"]
)
def test_is_model_supported_skip_model_name_validation(models_cls, skip: bool) -> None:
    """With --skip-model-name-validation, accept any model id."""
    mock_engine = MagicMock()
    mock_engine.model_config = MagicMock()
    mock_engine.model_config.max_model_len = 100
    models = models_cls(
        mock_engine if models_cls is OpenAIServingModels else mock_engine.model_config,
        [BaseModelPath(name="served", model_path="served")],
        skip_model_name_validation=skip,
    )

    serving = GenerateBaseServing(
        engine_client=mock_engine,
        models=models,
        request_logger=None,
    )

    assert serving._is_model_supported("served") is True
    assert serving._is_model_supported("not-a-registered-model") is skip
