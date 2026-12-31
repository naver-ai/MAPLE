"""
MAPLE
Copyright (c) 2026-present NAVER Cloud Corp.
SPDX-License-Identifier: Apache-2.0

Modified from https://github.com/kohjingyu/search-agents/blob/7c35ac9eb7fda663d821449efdfd44d360fd0e18/llms/tokenizers.py
"""
import tiktoken


class Tokenizer(object):
    """Tokenizer used only to truncate the text observation to `max_obs_length` tokens."""

    def __init__(self, provider: str, model_name: str) -> None:
        if provider == "openai":
            if any(x in model_name for x in ("gpt-5", "gpt-4.1")):
                # uses the same tokenizer as gpt-4o
                # https://github.com/openai/tiktoken/issues/464
                self.tokenizer = tiktoken.encoding_for_model("gpt-4o")
            else:
                self.tokenizer = tiktoken.encoding_for_model(model_name)
        else:
            raise NotImplementedError

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids)

    def __call__(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)
