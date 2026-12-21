# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from http import HTTPStatus

from fastapi import HTTPException
from jinja2 import TemplateError

from vllm.exceptions import (
    DisabledEndpointError,
    GenerationError,
    GracefulHTTPError,
    RetryableRequestError,
    UnsupportedMediaFragmentError,
    VLLMClientError,
    VLLMNotFoundError,
    VLLMUnprocessableEntityError,
    VLLMValidationError,
)

from ..engine.protocol import ErrorInfo
from .utils import sanitize_message


def streaming_error_json(exc: Exception, *, chat: bool = False) -> str:
    info = error_info(exc)
    if chat and isinstance(exc, GenerationError):
        info.type = "InternalServerError"
    return json.dumps({"error": info.model_dump()})


def error_info(exc: Exception) -> ErrorInfo:
    from vllm.v1.engine.exceptions import EngineDeadError

    message = None
    param = None
    match exc:
        case (
            HTTPException(status_code=status_code)
            | GracefulHTTPError(http_status=status_code)
        ):
            if isinstance(exc, HTTPException):
                message = str(exc.detail)
            err_type = (
                "BadRequestError"
                if status_code == HTTPStatus.BAD_REQUEST
                else HTTPStatus(status_code).phrase
            )
        case DisabledEndpointError():
            err_type, status_code = "PermissionDeniedError", HTTPStatus.FORBIDDEN
        case UnsupportedMediaFragmentError():
            err_type, status_code = (
                "MediaFragmentUnsupported",
                HTTPStatus.NOT_IMPLEMENTED,
            )
        case VLLMValidationError(message=message, parameter=param):
            err_type, status_code = "BadRequestError", HTTPStatus.BAD_REQUEST
        case VLLMUnprocessableEntityError(parameter=param):
            err_type, status_code = (
                "UnprocessableEntityError",
                HTTPStatus.UNPROCESSABLE_ENTITY,
            )
        case VLLMNotFoundError(parameter=param):
            err_type, status_code = "NotFoundError", HTTPStatus.NOT_FOUND
        case RetryableRequestError(status_code=status_code):
            err_type = "ServiceUnavailableError"
        case GenerationError(status_code=status_code):
            err_type = "InternalServerError"
        # Fallback for raw exceptions not yet migrated to VLLMError.
        case (
            VLLMClientError()
            | ValueError()
            | TypeError()
            | OverflowError()
            | TemplateError()
        ):
            err_type, status_code = "BadRequestError", HTTPStatus.BAD_REQUEST
        case NotImplementedError():
            err_type, status_code = "NotImplementedError", HTTPStatus.NOT_IMPLEMENTED
        case _:
            if isinstance(exc, EngineDeadError):
                message = exc.CLIENT_MESSAGE
            err_type, status_code = (
                "InternalServerError",
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    if message is None:
        message = str(exc)
    return ErrorInfo(
        message=sanitize_message(message), type=err_type, code=status_code, param=param
    )
