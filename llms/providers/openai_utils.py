"""
MAPLE
Copyright (c) 2026-present NAVER Cloud Corp.
SPDX-License-Identifier: Apache-2.0

Modified from https://github.com/kohjingyu/search-agents/blob/7c35ac9eb7fda663d821449efdfd44d360fd0e18/llms/providers/openai_utils.py
Modified from https://github.com/web-arena-x/webarena/blob/dce04686a56253aefba7b18a4fa0937cf1dc987b/llms/providers/openai_utils.py

Tools to generate from OpenAI prompts.
Adopted from https://github.com/zeno-ml/zeno-build/"""

import logging
import os
import random
import time
from typing import Any, Union

import openai
from openai import OpenAI

if "OPENAI_API_BASE" not in os.environ:
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
else:
    # Optional: an OpenAI-compatible endpoint.
    client = OpenAI(
        api_key=os.environ["OPENAI_API_KEY"], base_url=os.environ["OPENAI_API_BASE"]
    )


def retry_with_exponential_backoff(  # type: ignore
    func,
    initial_delay: float = 1,
    exponential_base: float = 2,
    jitter: bool = True,
    max_retries: int = 10,
    max_delay: float = 60,
    errors: tuple[Any] = (
        openai.RateLimitError,
        openai.BadRequestError,
        openai.InternalServerError,
        openai.APITimeoutError,
        openai.APIConnectionError,
    ),
):
    """Retry a function with exponential backoff."""

    def wrapper(*args, **kwargs):  # type: ignore
        # Initialize variables
        num_retries = 0
        delay = initial_delay

        # Loop until a successful response or max_retries is hit or an exception is raised
        while True:
            try:

                return func(*args, **kwargs)

            # Retry on specified errors
            except errors as e:
                # Increment retries
                num_retries += 1

                # Check if max retries has been reached
                if num_retries > max_retries:
                    raise

                # Increment the delay (capped at max_delay)
                delay = min(
                    delay * exponential_base * (1 + jitter * random.random()),
                    max_delay,
                )

                logging.warning(
                    f"OpenAI API error (attempt {num_retries}/{max_retries}): "
                    f"{type(e).__name__}: {e}. Sleeping {delay:.1f}s."
                )

                # Sleep for the delay
                time.sleep(delay)

            # Raise exceptions for any errors not specified
            except Exception as e:
                raise e

    return wrapper


@retry_with_exponential_backoff
def generate_from_openai_chat_completion(
    messages: list[dict[str, str]],
    model: str,
    temperature: float,
    max_tokens: int,
    top_p: float,
    context_length: int,
    stop_token: str | None = None,
    num_outputs: int = 1,
) -> Union[str, list[str]]:
    """Chat completion used by the policy model (action candidate generation)
    and the meta-policy model (meta-plan generation).

    Returns a single string when `num_outputs == 1`, otherwise a list with
    `num_outputs` sampled responses (one request with `n=num_outputs`).
    """
    if "OPENAI_API_KEY" not in os.environ:
        raise ValueError(
            "OPENAI_API_KEY environment variable must be set when using OpenAI API."
        )

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
        n=num_outputs,
    )
    if num_outputs > 1:
        answer: list[str] = [x.message.content for x in response.choices]
    else:
        answer: str = response.choices[0].message.content

    return answer


@retry_with_exponential_backoff
def create_chat_completions(
    client_obj,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    n: int = 1,
    stop: list | None = None,
    response_format: object | None = None,
) -> Any:
    """Thin wrapper around `client.chat.completions.create` (with retries) used by
    the candidate filter, the voting model, and the LLM-based evaluators.

    Parameters left as `None` are not sent, i.e., the API defaults are used.
    """
    params: dict[str, object] = {"model": model, "messages": messages}
    if temperature is not None:
        params["temperature"] = temperature
    if max_tokens is not None:
        params["max_tokens"] = max_tokens
    if top_p is not None:
        params["top_p"] = top_p
    if n is not None:
        params["n"] = n
    if stop is not None:
        params["stop"] = stop
    # Only include response_format when explicitly provided
    if response_format is not None:
        params["response_format"] = response_format

    return client_obj.chat.completions.create(**params)
