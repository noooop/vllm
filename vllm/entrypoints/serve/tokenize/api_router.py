# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from http import HTTPStatus

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from vllm.entrypoints.serve.engine.protocol import ErrorBody
from vllm.entrypoints.serve.tokenize.protocol import (
    DetokenizeRequest,
    TokenizeRequest,
)
from vllm.entrypoints.serve.tokenize.serving import ServingTokenization
from vllm.entrypoints.serve.utils.api_utils import (
    validate_json_request,
    with_cancellation,
)


def tokenization(request: Request) -> ServingTokenization:
    return request.app.state.serving_tokenization


router = APIRouter()


@router.post(
    "/tokenize",
    dependencies=[Depends(validate_json_request)],
    responses={
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorBody},
        HTTPStatus.NOT_FOUND.value: {"model": ErrorBody},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorBody},
        HTTPStatus.NOT_IMPLEMENTED.value: {"model": ErrorBody},
    },
)
@with_cancellation
async def tokenize(request: TokenizeRequest, raw_request: Request):
    handler = tokenization(raw_request)

    result = await handler.create_tokenize(request, raw_request)
    return JSONResponse(content=result.model_dump())


@router.post(
    "/detokenize",
    dependencies=[Depends(validate_json_request)],
    responses={
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorBody},
        HTTPStatus.NOT_FOUND.value: {"model": ErrorBody},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorBody},
    },
)
@with_cancellation
async def detokenize(request: DetokenizeRequest, raw_request: Request):
    handler = tokenization(raw_request)

    result = await handler.create_detokenize(request, raw_request)
    return JSONResponse(content=result.model_dump())


def attach_router(app: FastAPI):
    if getattr(app.state.args, "enable_tokenizer_info_endpoint", False):
        """Conditionally register the tokenizer info endpoint if enabled."""

        @router.get("/tokenizer_info")
        async def get_tokenizer_info(raw_request: Request):
            """Get comprehensive tokenizer information."""
            result = await tokenization(raw_request).get_tokenizer_info()
            return JSONResponse(content=result.model_dump())

    app.include_router(router)
