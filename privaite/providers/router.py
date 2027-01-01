from __future__ import annotations

import logging
from typing import Any

import litellm
from pydantic import TypeAdapter, ValidationError

from privaite.config.schema import ProviderConfig

logger = logging.getLogger("privaite.providers.router")
_DROP_PARAMS = TypeAdapter(bool)


class ProviderRouter:
    def __init__(self, providers: list[ProviderConfig]) -> None:
        self._model_map: dict[str, dict[str, Any]] = {}
        for p in providers:
            if p.model_name in self._model_map:
                # A silent last-wins overwrite routes traffic to a different
                # provider than the operator thinks; refuse to start instead.
                raise ValueError(f"Duplicate provider model_name alias '{p.model_name}' in config")
            params = p.litellm_params.model_dump(exclude_none=True)
            self._model_map[p.model_name] = params
            logger.info("Registered model alias: %s -> %s", p.model_name, params.get("model"))

    @property
    def models(self) -> list[str]:
        return list(self._model_map.keys())

    def has_model(self, alias: str) -> bool:
        return alias in self._model_map

    def resolve_model(self, alias: str) -> dict[str, Any]:
        if alias not in self._model_map:
            raise KeyError(f"Model alias '{alias}' not configured")
        return dict(self._model_map[alias])

    async def completion(self, model_alias: str, messages: list[dict], **kwargs: Any) -> Any:
        return await self._chat(model_alias, messages, False, kwargs)

    async def streaming_completion(
        self, model_alias: str, messages: list[dict], **kwargs: Any
    ) -> Any:
        return await self._chat(model_alias, messages, True, kwargs)

    async def _chat(
        self, model_alias: str, messages: list[dict], stream: bool, kwargs: dict[str, Any]
    ) -> Any:
        params = self.resolve_model(model_alias)
        model = params.pop("model")
        if model.startswith("openai/") and params.get("api_base"):
            extra_body = params.get("extra_body") or {}
            for key in ("reasoning", "reasoning_effort", "thinking"):
                if key in extra_body:
                    kwargs.pop(key, None)
            drop_params = params.get("drop_params", False)
            try:
                drop_params = _DROP_PARAMS.validate_python(
                    drop_params.strip() if isinstance(drop_params, str) else drop_params
                )
            except ValidationError:
                drop_params = False
            fields = (
                ("reasoning",)
                if litellm.drop_params is True or drop_params
                else ("reasoning", "thinking")
            )
            reasoning_options = {
                key: kwargs.pop(key) for key in fields if kwargs.get(key) is not None
            }
            if reasoning_options:
                params["extra_body"] = {**reasoning_options, **extra_body}
        return await litellm.acompletion(
            model=model, messages=messages, stream=stream, **params, **kwargs
        )

    async def text_completion(
        self, model_alias: str, prompt: str | list[str], **kwargs: Any
    ) -> Any:
        # atext_completion returns a real text_completion response (choices[].text)
        # and transparently wraps chat-only models; acompletion would come back
        # chat-shaped and the /v1/completions endpoint could never restore PII
        # from choices[].message.content it does not read.
        params = self.resolve_model(model_alias)
        model = params.pop("model")
        return await litellm.atext_completion(model=model, prompt=prompt, **params, **kwargs)

    async def streaming_text_completion(
        self, model_alias: str, prompt: str | list[str], **kwargs: Any
    ) -> Any:
        params = self.resolve_model(model_alias)
        model = params.pop("model")
        return await litellm.atext_completion(
            model=model, prompt=prompt, stream=True, **params, **kwargs
        )

    async def embedding(self, model_alias: str, input_text: str | list[str], **kwargs: Any) -> Any:
        params = self.resolve_model(model_alias)
        model = params.pop("model")
        return await litellm.aembedding(model=model, input=input_text, **params, **kwargs)
