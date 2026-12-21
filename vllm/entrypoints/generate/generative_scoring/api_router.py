# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from http import HTTPStatus

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from vllm.entrypoints.generate.generative_scoring.serving import (
    GenerativeScoringRequest,
    ServingGenerativeScoring,
)
from vllm.entrypoints.serve.engine.protocol import ErrorBody
from vllm.entrypoints.serve.utils.api_utils import (
    load_aware_call,
    validate_json_request,
    with_cancellation,
)

router = APIRouter()


def generative_scoring(request: Request) -> ServingGenerativeScoring | None:
    return request.app.state.serving_generative_scoring


@router.post(
    "/generative_scoring",
    dependencies=[Depends(validate_json_request)],
    responses={
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorBody},
        HTTPStatus.NOT_FOUND.value: {"model": ErrorBody},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorBody},
    },
)
@with_cancellation
@load_aware_call
async def create_generative_scoring(
    request: GenerativeScoringRequest, raw_request: Request
):
    handler = generative_scoring(raw_request)
    if handler is None:
        raise NotImplementedError(
            "The model does not support the Generative Scoring API"
        )

    result = await handler.create_generative_scoring(request, raw_request)
    return JSONResponse(content=result.model_dump())


def register_generative_scoring_api_router(app: FastAPI):
    app.include_router(router)
