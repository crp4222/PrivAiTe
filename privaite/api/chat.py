from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, Request

from privaite.api.dependencies import (
    get_config,
    get_pii_engine,
    get_provider_router,
    record_pii_stats,
)
from privaite.api.pipeline import (
    CHAT_PARAMS,
    call_provider,
    dump_response,
    forwarded_params,
    resolve_input,
    stream_or_error,
    validate_model,
)
from privaite.config.schema import GatewayContentPolicy, PrivAiTeConfig
from privaite.providers.router import ProviderRouter
from privaite.utils.errors import openai_error

logger = logging.getLogger("privaite.api.chat")

router = APIRouter(prefix="/v1")


async def _scrub_forwarded_fields(kwargs: dict, pii_engine: Any, mapping: Any) -> dict:
    """Scrub the text-bearing auxiliary request fields that the kwargs
    passthrough would otherwise forward verbatim: `prediction.content` (OpenAI
    predicted outputs carry the client's current document) and
    `web_search_options.user_location`. Request inputs only, nothing to restore."""
    out = dict(kwargs)
    prediction = out.get("prediction")
    if isinstance(prediction, dict) and "content" in prediction:
        new_prediction = dict(prediction)
        new_prediction["content"] = await pii_engine.process_request_value(
            prediction["content"], mapping
        )
        out["prediction"] = new_prediction
    web_search = out.get("web_search_options")
    if isinstance(web_search, dict) and "user_location" in web_search:
        new_web_search = dict(web_search)
        new_web_search["user_location"] = await pii_engine.process_request_value(
            web_search["user_location"], mapping
        )
        out["web_search_options"] = new_web_search
    return out


async def _restore_message(msg: dict, pii_engine: Any, mapping: Any) -> None:
    """De-anonymize one response message in place: content, the reasoning trace,
    the refusal, the audio transcript, and tool/function call arguments (restore
    parity with the streaming path)."""
    content = msg.get("content")
    if content:
        msg["content"] = await pii_engine.process_response(content, mapping)
    # Reasoning models echo placeholders in their traces too, and a refusal can
    # quote the request; the streaming path restores these, keep parity here.
    for field in ("reasoning_content", "reasoning", "refusal"):
        value = msg.get(field)
        if isinstance(value, str) and value:
            msg[field] = await pii_engine.process_response(value, mapping)
    audio = msg.get("audio")
    if isinstance(audio, dict) and isinstance(audio.get("transcript"), str) and audio["transcript"]:
        new_audio = dict(audio)
        new_audio["transcript"] = await pii_engine.process_response(audio["transcript"], mapping)
        msg["audio"] = new_audio
    tool_calls = msg.get("tool_calls")
    if tool_calls:
        msg["tool_calls"] = await pii_engine.process_response_tool_calls(tool_calls, mapping)
    function_call = msg.get("function_call")
    if function_call:
        msg["function_call"] = await pii_engine.process_response_function_call(
            function_call, mapping
        )


@router.post("/chat/completions", response_model=None)
async def chat_completions(
    request: Request,
    config: PrivAiTeConfig = Depends(get_config),
    pii_engine: Any = Depends(get_pii_engine),
    provider_router: ProviderRouter = Depends(get_provider_router),
):
    policy = config.gateway.content_policy if config.gateway.enabled else GatewayContentPolicy()
    custom_policy = policy != GatewayContentPolicy()
    if custom_policy and pii_engine is None:
        return openai_error("Privacy engine unavailable.", "server_error", 503)
    try:
        body = await request.json()
    except (ValueError, RecursionError):
        return openai_error("Request body must be valid JSON.", "invalid_request_error", 400)
    if not isinstance(body, dict):
        return openai_error("Request body must be a JSON object.", "invalid_request_error", 400)
    model = body.get("model")
    if not isinstance(model, str) or not model:
        return openai_error("model is required", "invalid_request_error", 400)
    messages = body.get("messages", [])
    stream = body.get("stream", False)

    error = validate_model(body, provider_router)
    if error is not None:
        if policy.unknown_fields == "reject":
            return openai_error("Unknown chat model.", "not_found_error", 404)
        return error

    handled = ("model", "messages", "stream")
    if policy.unknown_fields == "reject" and body.keys() - CHAT_PARAMS - set(handled):
        return openai_error(
            "Gateway declined an unsupported chat field.", "invalid_request_error", 400
        )
    kwargs, error = forwarded_params(body, handled, CHAT_PARAMS, config, model)
    if error is not None:
        return error

    async def _anonymize() -> tuple[tuple[list, dict], Any]:
        if custom_policy:
            from privaite.gateway.chat_policy import check_chat_policy, scrub_chat

            if policy.unknown_fields == "reject":
                anon, anon_kwargs, mapping = await scrub_chat(pii_engine, body, kwargs, policy)
                record_pii_stats(request, mapping)
                return (anon, anon_kwargs), mapping
            await check_chat_policy(pii_engine, body, policy)
        anon, mapping = await pii_engine.process_request(messages, kwargs)
        anon_kwargs = await _scrub_forwarded_fields(kwargs, pii_engine, mapping)
        record_pii_stats(request, mapping)
        return (anon, anon_kwargs), mapping

    (messages, kwargs), mapping, error = await resolve_input(
        config.pii.enabled and pii_engine is not None,
        (messages, kwargs),
        _anonymize,
        config,
        logger,
    )
    if error is not None:
        return error

    if stream:
        from privaite.streaming.handler import StreamingHandler

        deanon_config = config.pii.deanonymization if config.pii.enabled else None
        return await stream_or_error(
            lambda: provider_router.streaming_completion(
                model_alias=model, messages=messages, **kwargs
            ),
            lambda s: StreamingHandler.stream_response(
                litellm_stream=s, mapping=mapping, deanonymizer_config=deanon_config
            ),
            model,
            logger,
        )

    response, error = await call_provider(
        lambda: provider_router.completion(model_alias=model, messages=messages, **kwargs),
        model,
        logger,
    )
    if error is not None:
        return error

    if mapping and config.pii.deanonymization.enabled and pii_engine is not None:
        response_dict = dump_response(response)
        for choice in response_dict.get("choices", []):
            await _restore_message(choice.get("message", {}), pii_engine, mapping)
        return response_dict

    return dump_response(response)
