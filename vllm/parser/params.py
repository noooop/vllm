# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

from vllm.renderers.params import ChatParams

if TYPE_CHECKING:
    from vllm.config import ModelConfig
    from vllm.tool_parsers.utils import Tool


@dataclass(frozen=True, slots=True)
class ParserParams(ChatParams):
    """Resolved chat settings and parser inputs shared by all output choices."""

    tools: list[Tool] | None = None
    """Original API tools, before filtering or serialization for the template."""

    model_config: ModelConfig | None = None
    response_template: dict[str, Any] | None = None
    enable_auto_tools: bool | None = None

    @classmethod
    def from_chat_params(
        cls,
        chat_params: ChatParams,
        *,
        tools: list[Tool] | None = None,
        model_config: ModelConfig | None = None,
    ) -> ParserParams:
        # Preserve the resolved values without deep-copying template or media data.
        return cls(
            **{f.name: getattr(chat_params, f.name) for f in fields(ChatParams)},
            tools=tools,
            model_config=model_config,
        )
