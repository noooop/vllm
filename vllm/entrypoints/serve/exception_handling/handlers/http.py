# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from fastapi import HTTPException, Request
from starlette.responses import JSONResponse

from vllm.logger import init_logger

from ..error_response import error_info

logger = init_logger(__name__)


async def http_exception_handler(req: Request, exc: HTTPException):
    if req.app.state.args.log_error_stack:
        logger.exception(
            "HTTPException caught. Request id: %s",
            req.state.request_metadata.request_id
            if hasattr(req.state, "request_metadata")
            else None,
        )
    err = error_info(exc)
    return JSONResponse({"error": err.model_dump()}, status_code=err.code)
