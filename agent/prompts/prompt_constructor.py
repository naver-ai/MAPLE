"""
MAPLE
Copyright (c) 2026-present NAVER Cloud Corp.
SPDX-License-Identifier: Apache-2.0

Modified from https://github.com/kohjingyu/search-agents/blob/7c35ac9eb7fda663d821449efdfd44d360fd0e18/agent/prompts/prompt_constructor.py
Modified from https://github.com/web-arena-x/visualwebarena/blob/89f5af29305c3d1e9f97ce4421462060a70c9a03/agent/prompts/prompt_constructor.py

Prompt construction for MAPLE.

Naming note (kept identical to the code used for the paper experiments):
  * "overall policy" / "golden sequence"  == the meta-plan H = (h_1, ..., h_K)
  * "value function prompt"               == the prompt of the voting model V^vote
"""
import json
import re
import os
from pathlib import Path
from typing import Any, TypedDict
from PIL import Image

from browser_env import Action, ActionParsingError, Trajectory
from browser_env.env_config import URL_MAPPINGS
from browser_env.utils import StateInfo, pil_to_b64
from llms import lm_config
from llms.tokenizers import Tokenizer
from llms.utils import APIInput


class Instruction(TypedDict):
    """Instruction for constructing prompt"""

    intro: str
    examples: list[tuple[str, str]]
    template: str
    meta_data: dict[str, Any]


class PromptConstructor(object):
    def __init__(
        self,
        instruction_path: str | Path,
        lm_config: lm_config.LMConfig,
        tokenizer: Tokenizer,
    ):
        self.instruction_path = Path(instruction_path)
        self.obs_modality = "text"
        self.lm_config = lm_config
        instruction = json.load(open(self.instruction_path))
        instruction["examples"] = [tuple(e) for e in instruction["examples"]]
        self.instruction: Instruction = instruction
        self.tokenizer = tokenizer

    def _truncate_obs(self, obs: str) -> str:
        """Truncate the text observation to at most `max_obs_length` tokens."""
        max_obs_length = self.lm_config.gen_config["max_obs_length"]
        if max_obs_length:
            try:
                obs = self.tokenizer.decode(self.tokenizer.encode(obs)[:max_obs_length])  # type: ignore[arg-type]
            except:
                print(f"ERROR during tokenizer truncate. trying to remove backslashes... | original obs: {obs} | max_obs_length: {max_obs_length}")
                obs = re.sub(r'(\\{'+str(21)+r',})', '\\' * 20, obs)
                obs = self.tokenizer.decode(self.tokenizer.encode(obs)[:max_obs_length])  # type: ignore[arg-type]
        return obs

    def map_url_to_real(self, url: str) -> str:
        """Map the urls to their real world counterparts"""
        for i, j in URL_MAPPINGS.items():
            if i in url:
                url = url.replace(i, j)
        return url

    def map_url_to_local(self, url: str) -> str:
        """Map the urls to their local counterparts"""
        for i, j in URL_MAPPINGS.items():
            if j in url:
                url = url.replace(j, i)
            # https
            if j.replace("http", "https") in url:
                url = url.replace(j.replace("http", "https"), i)
        return url

    def _extract_action(self, response: str) -> str:
        raise NotImplementedError

    def extract_action(self, response: str) -> str:
        response = self._extract_action(response)
        response = self.map_url_to_local(response)
        return response


class MultimodalCoTPromptConstructor(PromptConstructor):
    """Builds the three multimodal (Set-of-Mark) prompts used by MAPLE:

    * `get_overall_policy_gen_prompt`: meta-plan generation (Eq. 3)
    * `construct`:                     meta-plan guided action candidate generation (Eq. 4-6)
    * `get_value_function_prompt`:     meta-plan guided voting for action selection (Eq. 7)
    """

    def __init__(
        self,
        instruction_path: str | Path,
        lm_config: lm_config.LMConfig,
        tokenizer: Tokenizer,
    ):
        super().__init__(instruction_path, lm_config, tokenizer)
        self.answer_phrase = self.instruction["meta_data"]["answer_phrase"]

    def construct(
        self,
        trajectory: Trajectory,
        intent: str,
        page_screenshot_img: Image.Image,
        images: list[Image.Image],
        meta_data: dict[str, Any] = {},
        overall_policy: str = None,
        use_all_act_history_overall_policy: bool = False,
    ) -> APIInput:
        intro = self.instruction["intro"]
        examples = self.instruction["examples"]
        template = self.instruction["template"]
        keywords = self.instruction["meta_data"]["keywords"]
        state_info: StateInfo = trajectory[-1]  # type: ignore[assignment]

        obs = self._truncate_obs(state_info["observation"][self.obs_modality])

        page = state_info["info"]["page"]
        url = page.url
        action_history = meta_data["action_history"]
        if overall_policy and use_all_act_history_overall_policy:
            # use action histories so far
            if len(action_history) > 1:
                previous_action_str = " -> ".join(action_history[1:])
            else:
                # None
                previous_action_str = action_history[-1]
        else:
            previous_action_str = action_history[-1]

        template_kwargs = {
            "objective": intent,
            "url": self.map_url_to_real(url),
            "observation": obs,
            "previous_action": previous_action_str
        }
        if overall_policy:
            template_kwargs["overall_policy"] = overall_policy

        current = template.format(**template_kwargs)

        assert all([f"{{k}}" not in current for k in keywords])

        prompt = self.get_lm_api_input(
            intro, examples, current, page_screenshot_img, images
        )
        return prompt

    def _extract_action(self, response: str) -> str:
        # find the first occurence of action
        action_splitter = self.instruction["meta_data"]["action_splitter"]
        pattern = rf"{action_splitter}((.|\n)*?){action_splitter}"
        match = re.search(pattern, response)
        if match:
            return match.group(1).strip()
        else:
            raise ActionParsingError(
                f'Cannot find the answer phrase "{self.answer_phrase}" in "{response}"'
            )

    def get_overall_policy_gen_prompt(
        self,
        intent: str,
        images: list[Image.Image],
        current_page_image: Image.Image = None,
    ) -> APIInput:
        """Prompt for the meta-policy model that generates the meta-plan."""
        system_prompt = self.instruction["overall_policy_gen_prompt"]["system"]
        user_prompt = self.instruction["overall_policy_gen_prompt"]["user_prompt"]

        if "openai" in self.lm_config.provider:
            if self.lm_config.mode == "chat":
                message = [
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": system_prompt}],
                    },
                    {
                        "role": "user" if any(x in self.lm_config.model for x in ("Qwen2.5-VL", "Qwen3", "gpt-4o", "gpt-5", "gpt-4.1")) else "system",
                        "content": [
                            {"type": "text", "text": user_prompt.format(intent=intent)}
                        ],
                    }
                ]
                for image_i, image in enumerate(images):
                    message[-1]["content"].extend(
                        [
                            {
                                "type": "text",
                                "text": f"Input image {image_i+1}",
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": pil_to_b64(image)},
                                # "image_url": {"url": None},
                            },
                        ]
                    )

                if current_page_image:
                    message[-1]["content"].extend(
                        [
                            {
                                "type": "text",
                                "text": f"Current webscreen page screenshot",
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": pil_to_b64(current_page_image)},
                                # "image_url": {"url": None},
                            },
                        ]
                    )
                return message

    def get_value_function_prompt(
        self,
        intent: str,
        intent_images: list[Image.Image] = None, # intent images
        overall_policy: list[dict] = None,
        past_actions: list[str] = None,
        screenshots: list[Image.Image] = None,
        tabs: list[str] = None,
        current_url: str = None,
        trajectory: Trajectory = None,
        target_action_candidates: list[str] = None
    ) -> APIInput:
        # preprocess
        overall_policy_str = "\n".join([f"{i+1}. {stage['stage_name']}: {stage['description']}" for i, stage in enumerate(overall_policy)])
        if len(past_actions) > 1:
            past_actions_str = " -> ".join(past_actions[1:])
        else:
            # None
            past_actions_str = past_actions[-1]
        past_page_images = screenshots[:-1] # TODO: if len(past_page_images) == 0: previous screenshots: None
        current_page_image = screenshots[-1]

        state_info: StateInfo = trajectory[-1]  # type: ignore[assignment]
        obs = self._truncate_obs(state_info["observation"][self.obs_modality])

        if target_action_candidates:
            target_action_candidates_str = json.dumps(target_action_candidates, indent=2)
        else:
            target_action_candidates_str = None

        # define prompts
        system_prompt = self.instruction["value_function_prompt"]["system"]
        examples = self.instruction["value_function_prompt"]["examples"]

        if "openai" in self.lm_config.provider:
            if self.lm_config.mode == "chat":
                # system
                message = [
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": system_prompt}],
                    }
                ]

                # few-shot
                for (x, y, z) in examples:
                    example_img = Image.open(z)
                    x = x.replace("<HOSTNAME>", os.environ["HOSTNAME"])
                    x_before_curr_image, x_after_curr_image = x.split("<CURRENT_SCREENSHOT_IMAGE>")

                    y = y.replace("<HOSTNAME>", os.environ["HOSTNAME"])
                    message.append(
                        {
                            "role": "user" if any(x in self.lm_config.model for x in ("Qwen2.5-VL", "Qwen3", "gpt-4o", "gpt-5", "gpt-4.1")) else "system",
                            "name": "example_user",
                            "content": [
                                {"type": "text", "text": x_before_curr_image},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": pil_to_b64(example_img)
                                        # "url": None
                                    },
                                },
                                {"type": "text", "text": x_after_curr_image},
                            ],
                        }
                    )
                    message.append(
                        {
                            "role": "user" if any(x in self.lm_config.model for x in ("Qwen2.5-VL", "Qwen3", "gpt-4o", "gpt-5", "gpt-4.1")) else "system",
                            "name": "example_assistant",
                            "content": [{"type": "text", "text": y}],
                        }
                    )

                # current
                current_content = [
                    {
                        "type": "text",
                        "text": f"The user's task: {intent}",
                    }
                ]
                if intent_images:
                    for intent_image_idx, intent_image in enumerate(intent_images):
                        current_content.append(
                            {
                                "type": "text",
                                "text": f"The user's reference images ({intent_image_idx + 1}): ",
                            }
                        )
                        current_content.append(
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": pil_to_b64(intent_image)
                                    # "url": None
                                },
                            }
                        )
                else:
                    current_content.append(
                        {
                            "type": "text",
                            "text": f"The user's reference images: None",
                        }
                    )

                current_content.append(
                    {
                        "type": "text",
                        "text": f"The golden sequence: \n{overall_policy_str}",
                    }
                )
                current_content.append(
                    {
                        "type": "text",
                        "text": f"The previous actions: {past_actions_str}",
                    }
                )
                if len(past_page_images) > 0:
                    current_content.append(
                        {
                            "type": "text",
                            "text": f"The previous screenshots: ",
                        }
                    )
                    for past_page_image_idx, past_page_image in enumerate(past_page_images):
                        current_content.append(
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": pil_to_b64(past_page_image)
                                    # "url": None
                                },
                            }
                        )
                else:
                    current_content.append(
                        {
                            "type": "text",
                            "text": f"The previous screenshots: None",
                        }
                    )

                current_content.append(
                    {
                        "type": "text",
                        "text": f"The open tabs: {tabs}",
                    }
                )

                current_content.append(
                    {
                        "type": "text",
                        "text": f"The current web page's URL: {current_url}",
                    }
                )

                current_content.append(
                    {
                        "type": "text",
                        "text": f"The current screenshot: ",
                    }
                )
                current_content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": pil_to_b64(current_page_image)
                            # "url": None
                        },
                    }
                )

                current_content.append(
                    {
                        "type": "text",
                        "text": f"The observation: {obs}",
                    }
                )

                if target_action_candidates_str:
                    current_content.append(
                        {
                            "type": "text",
                            "text": f"The target actions: {target_action_candidates_str}",
                        }
                    )

                message.append({"role": "user", "content": current_content})

                return message

    def get_lm_api_input(
        self,
        intro: str,
        examples: list[tuple[str, str, str]],
        current: str,
        page_screenshot_img: Image.Image,
        images: list[Image.Image],
    ) -> APIInput:
        """Return the require format for an API"""
        message: list[dict[str, str]] | str | list[str | Image.Image]
        if "openai" in self.lm_config.provider:
            if self.lm_config.mode == "chat":
                message = [
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": intro}],
                    }
                ]
                for (x, y, z) in examples:
                    example_img = Image.open(z)
                    message.append(
                        {
                            "role": "user" if any(x in self.lm_config.model for x in ("Qwen2.5-VL", "Qwen3", "gpt-4o", "gpt-5", "gpt-4.1")) else "system",
                            "name": "example_user",
                            "content": [
                                {"type": "text", "text": x},
                                {
                                    "type": "text",
                                    "text": "IMAGES: (1) current page screenshot",
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": pil_to_b64(example_img)
                                        # "url": None
                                    },
                                },
                            ],
                        }
                    )
                    message.append(
                        {
                            "role": "user" if any(x in self.lm_config.model for x in ("Qwen2.5-VL", "Qwen3", "gpt-4o", "gpt-5", "gpt-4.1")) else "system",
                            "name": "example_assistant",
                            "content": [{"type": "text", "text": y}],
                        }
                    )

                # Encode images and page_screenshot_img as base64 strings.
                current_prompt = current
                content = [
                    {
                        "type": "text",
                        "text": "IMAGES: (1) current page screenshot",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": pil_to_b64(page_screenshot_img)},
                        # "image_url": {"url": None},
                    },
                ]
                for image_i, image in enumerate(images):
                    content.extend(
                        [
                            {
                                "type": "text",
                                "text": f"({image_i+2}) input image {image_i+1}",
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": pil_to_b64(image)},
                                # "image_url": {"url": None},
                            },
                        ]
                    )
                content = [{"type": "text", "text": current_prompt}] + content

                message.append({"role": "user", "content": content})
                return message
            else:
                raise ValueError(
                    f"GPT-4V models do not support mode {self.lm_config.mode}"
                )
        else:
            raise NotImplementedError(
                f"Provider {self.lm_config.provider} not implemented"
            )
