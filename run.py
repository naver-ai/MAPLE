"""
MAPLE
Copyright (c) 2026-present NAVER Cloud Corp.
SPDX-License-Identifier: Apache-2.0

Modified from https://github.com/kohjingyu/search-agents/blob/7c35ac9eb7fda663d821449efdfd44d360fd0e18/run.py
Modified from https://github.com/web-arena-x/webarena/blob/dce04686a56253aefba7b18a4fa0937cf1dc987b/run.py

Run MAPLE end-to-end on VisualWebArena.

For every task:
  1. the meta-policy model generates a meta-plan (or a cached one is loaded),
  2. at every step the policy model samples N action candidates guided by the
     meta-plan, and the most frequent unique ones are kept,
  3. the voting model selects the candidate that best advances the next
     incomplete subtask of the meta-plan by majority voting over M rounds,
  4. the selected action is executed in the browser.

Modified from https://github.com/kohjingyu/search-agents/blob/main/run.py
(which is based on https://github.com/web-arena-x/webarena/blob/main/run.py).

Naming note: in the code, the meta-plan is called "overall policy" (and "golden
sequence" inside the voting prompt), and the voting prompt is called "value
function prompt".
"""
import argparse
import glob
import json
import logging
import os
import random
import subprocess
import tempfile
import time
from pathlib import Path
from html import escape

import openai
import requests
import torch
from PIL import Image

from agent import construct_agent
from browser_env import (
    Action,
    ActionTypes,
    ScriptBrowserEnv,
    StateInfo,
    Trajectory,
    create_stop_action,
)
from browser_env.actions import is_equivalent
from browser_env.auto_login import get_site_comb_from_filepath
from browser_env.helper_functions import (
    RenderHelper,
    get_action_description,
)
from evaluation_harness import evaluator_router, image_utils
from llms import (
    call_llm
)

DATASET = os.environ["DATASET"]

LOG_FOLDER = "log_files"
Path(LOG_FOLDER).mkdir(parents=True, exist_ok=True)
LOG_FILE_NAME = f"{LOG_FOLDER}/log_{time.strftime('%Y%m%d%H%M%S', time.localtime())}_{random.randint(0, 10000)}.log"

logger = logging.getLogger("logger")
logger.setLevel(logging.INFO)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)
logger.addHandler(console_handler)

file_handler = logging.FileHandler(LOG_FILE_NAME)
file_handler.setLevel(logging.DEBUG)
logger.addHandler(file_handler)

# Set the log format
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)


def config() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run end-to-end evaluation of MAPLE on VisualWebArena"
    )
    parser.add_argument(
        "--render", action="store_true", help="Render the browser"
    )

    parser.add_argument(
        "--slow_mo",
        type=int,
        default=0,
        help="Slow down the browser by the specified amount",
    )
    parser.add_argument(
        "--action_set_tag", default="som", help="Action type"
    )
    parser.add_argument(
        "--observation_type",
        choices=[
            "accessibility_tree",
            "accessibility_tree_with_captioner",
            "html",
            "image",
            "image_som",
        ],
        default="image_som",
        help="Observation type",
    )
    parser.add_argument(
        "--current_viewport_only",
        action="store_true",
        help="Only use the current viewport for the observation",
    )
    parser.add_argument("--viewport_width", type=int, default=1280)
    parser.add_argument("--viewport_height", type=int, default=2048)
    parser.add_argument("--save_trace_enabled", action="store_true")
    parser.add_argument("--sleep_after_execution", type=float, default=0.0)
    parser.add_argument(
        "--env_seed",
        type=int,
        default=None,
        help="environment seed. default: None (non-reproducible actions)",
    )

    parser.add_argument("--max_steps", type=int, default=30)

    # agent config
    parser.add_argument(
        "--agent_type",
        type=str,
        default="webgpagent",
        choices=["webgpagent"],
        help="webgpagent = MAPLE (meta-plan guided action generation + voting-based action selection)",
    )
    parser.add_argument(
        "--instruction_path",
        type=str,
        required=True,
        help="Prompt file, e.g., agent/prompts/jsons/maple_classifieds.json",
    )
    parser.add_argument(
        "--parsing_failure_th",
        help="When consecutive parsing failures exceed this threshold, the agent will terminate early.",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--repeating_action_failure_th",
        help="When consecutive repeated actions exceed this threshold, the agent will terminate early.",
        type=int,
        default=5,
    )

    parser.add_argument("--test_config_base_dir", type=str, required=True)

    parser.add_argument(
        "--eval_captioning_model_device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device to run eval captioning model on. By default, runs it on CPU.",
    )
    parser.add_argument(
        "--eval_captioning_model",
        type=str,
        default="Salesforce/blip2-flan-t5-xl",
        choices=["Salesforce/blip2-flan-t5-xl"],
        help="Captioning backbone for VQA-type evals.",
    )
    parser.add_argument(
        "--captioning_model",
        type=str,
        default="Salesforce/blip2-flan-t5-xl",
        choices=["Salesforce/blip2-flan-t5-xl", "llava-hf/llava-1.5-7b-hf"],
        help="Captioning backbone for the image alt text in the Set-of-Mark observation.",
    )

    # lm config
    parser.add_argument("--provider", type=str, default="openai", choices=["openai"])
    parser.add_argument("--model", type=str, default="gpt-4o-2024-05-13")
    parser.add_argument("--mode", type=str, default="chat", choices=["chat"])
    parser.add_argument("--temperature", type=float, default=1.0, help="tau_g: temperature of the policy model (and of the meta-policy model)")
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--context_length", type=int, default=0)
    parser.add_argument("--max_tokens", type=int, default=384)
    parser.add_argument("--stop_token", type=str, default=None)
    parser.add_argument(
        "--max_retry",
        type=int,
        help="max retry times to perform generations when parsing fails",
        default=1,
    )
    parser.add_argument(
        "--max_obs_length",
        type=int,
        help="when not zero, will truncate the observation to this length before feeding to the model",
        default=3840,
    )

    # meta-plan config
    parser.add_argument("--use_overall_policy", action="store_true", help="use the meta-plan (required for MAPLE)")
    parser.add_argument("--use_curr_screenshot_for_overall_policy", action="store_true", help="give the screenshot of the initial page to the meta-policy model when generating the meta-plan")
    parser.add_argument("--use_all_act_history_overall_policy", action="store_true", help="give the full action history to the policy model (if not set, only the last action is given)")
    parser.add_argument(
        "--overall_policy_gen_result_dir",
        type=str,
        default=None,
        help="Directory of the meta-plan cache (one <task_id>.json per task). An existing meta-plan is loaded "
        "instead of being re-generated; a newly generated one is saved here. "
        "default: <test_config_base_dir>_current_screen_overall_policy if --use_curr_screenshot_for_overall_policy "
        "else <test_config_base_dir>_overall_policy",
    )

    # action generation / selection config
    parser.add_argument(
        "--branching_factor",
        type=int,
        default=5,
        help="Number of most frequently generated unique action candidates that are passed to action selection.",
    )
    parser.add_argument(
        "--num_max_action_outputs",
        type=int,
        default=20,
        help="N: number of action candidates sampled from the policy model per step. default: 20",
    )
    parser.add_argument(
        "--num_of_scoring",
        type=int,
        help="M: number of voting rounds per step. default: 20",
        default=20,
    )

    # example config
    parser.add_argument("--test_idx", type=str, default=None, help="Idx to test")
    parser.add_argument("--test_start_idx", type=int, default=0)
    parser.add_argument("--test_end_idx", type=int, default=910)

    # logging related
    parser.add_argument("--result_dir", type=str, default="")
    args = parser.parse_args()

    # check the whether the action space is compatible with the observation space
    if (
        args.action_set_tag == "id_accessibility_tree"
        and args.observation_type
        not in [
            "accessibility_tree",
            "accessibility_tree_with_captioner",
            "image_som",
        ]
    ):
        raise ValueError(
            f"Action type {args.action_set_tag} is incompatible with the observation type {args.observation_type}"
        )

    if not args.use_overall_policy:
        parser.error("MAPLE requires the meta-plan: please pass --use_overall_policy")

    return args


def early_stop(
    trajectory: Trajectory, max_steps: int, thresholds: dict[str, int]
) -> tuple[bool, str]:
    """Check whether need to stop early"""

    # reach the max step
    num_steps = (len(trajectory) - 1) / 2
    if num_steps >= max_steps:
        return True, f"Reach max steps {max_steps}"

    last_k_actions: list[Action]
    action_seq: list[Action]

    # Case: parsing failure for k times
    k = thresholds["parsing_failure"]
    last_k_actions = trajectory[1::2][-k:]  # type: ignore[assignment]
    if len(last_k_actions) >= k:
        if all(
            [
                action["action_type"] == ActionTypes.NONE
                for action in last_k_actions
            ]
        ):
            return True, f"Failed to parse actions for {k} times"

    # Case: same action for k times
    k = thresholds["repeating_action"]
    last_k_actions = trajectory[1::2][-k:]  # type: ignore[assignment]
    action_seq = trajectory[1::2]  # type: ignore[assignment]

    if len(action_seq) == 0:
        return False, ""

    last_action: Action = action_seq[-1]

    if last_action["action_type"] != ActionTypes.TYPE:
        if len(last_k_actions) >= k:
            if all(
                [
                    is_equivalent(action, last_action)
                    for action in last_k_actions
                ]
            ):
                return True, f"Same action for {k} times"

    else:
        # check the action sequence
        if (
            sum([is_equivalent(action, last_action) for action in action_seq])
            >= k
        ):
            return True, f"Same typing action for {k} times"

    return False, ""


def test(
    args: argparse.Namespace,
    config_file_list: list[str]
) -> None:
    scores = []
    max_steps = args.max_steps
    branching_factor = args.branching_factor
    num_max_action_outputs = args.num_max_action_outputs

    early_stop_thresholds = {
        "parsing_failure": args.parsing_failure_th,
        "repeating_action": args.repeating_action_failure_th,
    }

    if args.observation_type in [
        "accessibility_tree_with_captioner",
        "image_som",
    ]:
        device = torch.device("cuda") if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        caption_image_fn = image_utils.get_captioning_fn(
            device, dtype, args.captioning_model
        )
    else:
        caption_image_fn = None

    # Load a (possibly different) captioning model for running VQA evals.
    if DATASET == 'visualwebarena':
        if (
            caption_image_fn
            and args.eval_captioning_model == args.captioning_model
        ):
            eval_caption_image_fn = caption_image_fn
        else:
            eval_caption_image_fn = image_utils.get_captioning_fn(
                args.eval_captioning_model_device,
                torch.float16
                if (
                    torch.cuda.is_available()
                    and args.eval_captioning_model_device == "cuda"
                )
                else torch.float32,
                args.eval_captioning_model,
            )
    else:
        caption_image_fn = None
        eval_caption_image_fn = None

    agent = construct_agent(
        args,
        captioning_fn=caption_image_fn
        if args.observation_type == "accessibility_tree_with_captioner"
        else None,
    )  # NOTE: captioning_fn here is used for captioning input images.

    env = ScriptBrowserEnv(
        headless=not args.render,
        slow_mo=args.slow_mo,
        observation_type=args.observation_type,
        current_viewport_only=args.current_viewport_only,
        viewport_size={
            "width": args.viewport_width,
            "height": args.viewport_height,
        },
        save_trace_enabled=args.save_trace_enabled,
        sleep_after_execution=args.sleep_after_execution,
        # NOTE: captioning_fn here is used for the image alt text of the observation.
        # This can be different from the captioning model used for evals.
        captioning_fn=caption_image_fn,
    )

    for config_file in config_file_list:
        render_helper = RenderHelper(
                config_file, args.result_dir, args.action_set_tag
            )

        # retry if Unhandled Error, 5 times
        max_retry = 5
        retry_count = 0
        while retry_count <= max_retry:
            try:
                # Load task.
                with open(config_file) as f:
                    _c = json.load(f)
                    intent = _c["intent"]
                    task_id = _c["task_id"]
                    image_paths = _c.get("image", None)
                    images = []

                    # automatically login
                    if _c["storage_state"]:
                        cookie_file_name = os.path.basename(_c["storage_state"])
                        comb = get_site_comb_from_filepath(cookie_file_name)
                        temp_dir = tempfile.mkdtemp()
                        # subprocess to renew the cookie
                        subprocess.run(
                            [
                                "python3",
                                "-m",
                                "browser_env.auto_login",
                                "--auth_folder",
                                temp_dir,
                                "--site_list",
                                *comb,
                            ]
                        )
                        _c["storage_state"] = f"{temp_dir}/{cookie_file_name}"
                        assert os.path.exists(_c["storage_state"])
                        # update the config file
                        config_file = f"{temp_dir}/{os.path.basename(config_file)}"
                        with open(config_file, "w") as f:
                            json.dump(_c, f)

                    # Load input images for the task, if any.
                    if image_paths is not None:
                        if isinstance(image_paths, str):
                            image_paths = [image_paths]
                        for image_path in image_paths:
                            # Load image either from the web or from a local path.
                            if image_path.startswith("http"):
                                input_image = Image.open(requests.get(image_path, stream=True).raw)
                            else:
                                input_image = Image.open(image_path)

                            images.append(input_image)

                logger.info(f"[Config file]: {config_file}")
                logger.info(f"[Intent]: {intent}")

                agent.reset(config_file)
                trajectory: Trajectory = []
                obs, info = env.reset(
                    options={"config_file": config_file},
                    **({"seed": args.env_seed} if args.env_seed is not None else {}),
                )
                state_info: StateInfo = {"observation": obs, "info": info, "url": env.page.url}
                trajectory.append(state_info)

                meta_data = {"action_history": ["None"]}
                step_idx = 0

                # ===== Meta-plan (a.k.a. overall policy) =====
                # Load the cached meta-plan of this task if it exists; otherwise let the
                # meta-policy model generate it from the task intent (and, optionally, the
                # screenshot of the initial page) and cache it.
                if args.overall_policy_gen_result_dir is not None:
                    overall_policy_gen_result_dir = args.overall_policy_gen_result_dir
                elif args.use_curr_screenshot_for_overall_policy:
                    overall_policy_gen_result_dir = args.test_config_base_dir + "_current_screen_overall_policy"
                else:
                    overall_policy_gen_result_dir = args.test_config_base_dir + "_overall_policy"
                if not os.path.exists(overall_policy_gen_result_dir):
                    os.makedirs(overall_policy_gen_result_dir, exist_ok=True)

                # load first, call llm if only not exists
                overall_policy_file = os.path.join(overall_policy_gen_result_dir, os.path.basename(config_file))
                if os.path.exists(overall_policy_file):
                    print(f"Loading existing meta-plan from {overall_policy_file}...")
                    with open(overall_policy_file, "r") as f:
                        overall_policy = json.load(f)
                else:
                    current_page_image = Image.fromarray(obs["image"])

                    num_retry = 5
                    count = 0
                    overall_policy_gen_prompt = agent.prompt_constructor.get_overall_policy_gen_prompt(
                        intent, images, current_page_image if args.use_curr_screenshot_for_overall_policy else None,
                    )

                    while True:
                        try:
                            overall_policy_str = call_llm(agent.lm_config, overall_policy_gen_prompt)
                            # Extract JSON from markdown code block if present
                            overall_policy_str_cleaned = overall_policy_str.strip()
                            if overall_policy_str_cleaned.startswith("```"):
                                # Remove opening ```json or ```
                                lines = overall_policy_str_cleaned.split('\n')
                                # Remove first line (```json or ```)
                                lines = lines[1:]
                                # Remove last line if it's ```
                                if lines and lines[-1].strip() == "```":
                                    lines = lines[:-1]
                                overall_policy_str_cleaned = '\n'.join(lines)
                            overall_policy = json.loads(overall_policy_str_cleaned)
                            with open(overall_policy_file, "w") as f:
                                json.dump(overall_policy, f)
                            break
                        except Exception as e:
                            if count > num_retry:
                                overall_policy = None
                                import traceback
                                print(f"Generate meta-plan failed after {num_retry} retries...{traceback.format_exc()}")
                                break
                            count += 1

                while True:
                    step_idx += 1
                    early_stop_flag, stop_info = early_stop(
                        trajectory, max_steps, early_stop_thresholds
                    )
                    # Prepare kwargs
                    kwargs = {
                        "images": images,
                        "meta_data": meta_data,
                    }
                    # voting results of this step (only used for rendering)
                    scores_dict, reasonings_dict, best_action_str = None, None, None

                    if early_stop_flag:
                        action = create_stop_action(f"Early stop: {stop_info}")
                    else:
                        # ===== Action candidate generation guided by the meta-plan =====
                        kwargs["branching_factor"] = branching_factor
                        kwargs["num_max_outputs"] = num_max_action_outputs
                        kwargs["use_all_act_history_overall_policy"] = args.use_all_act_history_overall_policy
                        kwargs["overall_policy"] = json.dumps(overall_policy, indent=2)
                        try:
                            action = agent.next_action(
                                trajectory,
                                intent,
                                **kwargs
                            )
                        except ValueError as e:
                            # get the error message
                            action = create_stop_action(f"ERROR: {str(e)}")

                    try:
                        # ===== Action selection guided by the meta-plan =====
                        if type(action) == list:
                            from agent.webgpagent.controller import select_actions
                            from agent.webgpagent.voting import (
                                evaluate_wo_simulation,
                            )

                            # get screenshot history
                            history_images_pil = [
                                Image.fromarray(el["observation"]["image"])
                                for i, el in enumerate(trajectory)
                                if i % 2
                                == 0  # parse only state in the state-action-state-action,... list
                            ]

                            # get action history
                            history_actions = meta_data["action_history"]

                            current_url = env.page.url
                            random.shuffle(action)  # shuffle candidate actions

                            # for each action candidate, convert into str
                            action_str = [
                                get_action_description(
                                    el,
                                    state_info["info"]["observation_metadata"],
                                    action_set_tag=args.action_set_tag,
                                    prompt_constructor=None,
                                )
                                for el in action
                            ]

                            # self-refine: filter out the candidates that are clearly irrelevant
                            selected_actions_indices = select_actions(
                                history_images_pil,
                                history_actions,
                                intent,
                                current_url,
                                action_str,
                                model=args.model
                            )

                            selected_actions_indices = [
                                int(i)
                                for i in selected_actions_indices
                                if str(i).isdigit()
                            ]
                            # If no relevant actions remained, use the original `action` list
                            if not selected_actions_indices:
                                refined_action = action
                                refined_action_str = action_str
                            else:
                                refined_action = [
                                    action[i] for i in selected_actions_indices
                                ]
                                refined_action_str = [
                                    action_str[i] for i in selected_actions_indices
                                ]
                            # self-refine finish

                            refined_action_str2frequency_scores = {}
                            for refined_action_el, refined_action_str_el in zip(refined_action, refined_action_str):
                                refined_action_str2frequency_scores[refined_action_str_el] = refined_action_el["prob"]

                            # voting with few-shot reasoning examples
                            value_function_prompt = agent.prompt_constructor.get_value_function_prompt(
                                intent=intent,
                                intent_images=images,
                                overall_policy=overall_policy,
                                past_actions=history_actions,
                                screenshots=history_images_pil,
                                tabs=_c.get("sites", None),
                                current_url=current_url,
                                trajectory=trajectory,
                                target_action_candidates=refined_action_str
                            )

                            scores_dict, reasonings_dict = evaluate_wo_simulation(
                                value_function_prompt,
                                refined_action_str,
                                refined_action_str2frequency_scores,
                                models=[args.model],
                                n=args.num_of_scoring,
                                num_workers=50
                            )

                            # pick the action with the most votes
                            best_action_str = max(scores_dict, key=scores_dict.get)
                            action = refined_action[
                                refined_action_str.index(best_action_str)
                            ]
                    except Exception as e:
                        print("Error: ", e)
                        # get the error message
                        action = create_stop_action(f"ERROR: {str(e)}")

                    # Now we can actually execute the selected action.
                    trajectory.append(action)

                    action_str = get_action_description(
                        action,
                        state_info["info"]["observation_metadata"],
                        action_set_tag=args.action_set_tag,
                        prompt_constructor=None,
                    )
                    additional_text = []
                    val = kwargs.get("overall_policy", None)
                    if val:
                        additional_text.append(
                            f"overall_policy:<pre>{escape(val)}</pre>"
                        )
                    # add the number of votes of each action candidate
                    if scores_dict is not None:
                        additional_text.append(
                            f"actions_scores_dict:<pre>{escape(json.dumps(scores_dict, indent=2))}</pre>"
                        )
                    # add the voting rationales
                    try:
                        # print the best action's reasonings up to 3
                        additional_text.append(
                            f"best_action_voting_reasonings:<pre>{escape(json.dumps(reasonings_dict[best_action_str][:3], indent=2))}</pre>"
                        )
                    except:
                        pass

                    render_helper.render(
                        action, state_info, meta_data, args.render_screenshot, additional_text
                    )

                    meta_data["action_history"].append(action_str)

                    if action["action_type"] == ActionTypes.STOP:
                        break

                    obs, _, terminated, _, info = env.step(action)
                    state_info = {"observation": obs, "info": info, "url": env.page.url}
                    trajectory.append(state_info)

                    if terminated:
                        # add a action place holder
                        trajectory.append(create_stop_action(""))
                        break

                # NOTE: eval_caption_image_fn is used for running eval_vqa functions.
                evaluator = evaluator_router(
                    config_file, captioning_fn=eval_caption_image_fn
                )
                score = evaluator(
                    trajectory=trajectory,
                    config_file=config_file,
                    page=env.page
                )

                scores.append(score)

                if score == 1:
                    logger.info(f"[Result] (PASS) {config_file}")
                else:
                    logger.info(f"[Result] (FAIL) {config_file}")

                if args.save_trace_enabled:
                    env.save_trace(
                        Path(args.result_dir) / "traces" / f"{task_id}.zip"
                    )
                break

            except openai.OpenAIError as e:
                logger.info(f"[OpenAI Error Trial {retry_count + 1}] {repr(e)}")

                retry_count += 1
                if retry_count > max_retry:
                    logger.info(f"[Unhandled Error] OpenAI Retry limit exceeded: {repr(e)}")
                    import traceback

                    # write to error file
                    with open(Path(args.result_dir) / "error.txt", "a") as f:
                        f.write(f"[Config file]: {config_file}\n")
                        f.write(f"[Unhandled Error] {repr(e)}\n")
                        f.write(traceback.format_exc())  # write stack trace to file
                    break

            except Exception as e:
                logger.info(f"[Unhandled Error {retry_count + 1}] {repr(e)}]")
                import traceback

                # write to error file
                with open(Path(args.result_dir) / "error.txt", "a") as f:
                    f.write(f"[Config file]: {config_file}\n")
                    f.write(f"[Unhandled Error] {repr(e)}\n")
                    f.write(traceback.format_exc())  # write stack trace to file

                retry_count += 1
                if retry_count > max_retry:
                    logger.info(f"[Unhandled Error] {repr(e)}")
                    break

        render_helper.close()

    env.close()
    if len(scores):
        logger.info(f"Average score: {sum(scores) / len(scores)}")


def prepare(args: argparse.Namespace) -> None:
    # prepare result dir
    result_dir = args.result_dir
    if not result_dir:
        result_dir = (
            f"cache/results_{time.strftime('%Y%m%d%H%M%S', time.localtime())}"
        )
    if not Path(result_dir).exists():
        Path(result_dir).mkdir(parents=True, exist_ok=True)
        args.result_dir = result_dir
        logger.info(f"Create result dir: {result_dir}")

    if not (Path(result_dir) / "traces").exists():
        (Path(result_dir) / "traces").mkdir(parents=True)

    # log the log file
    with open(os.path.join(result_dir, "log_files.txt"), "a+") as f:
        f.write(f"{LOG_FILE_NAME}\n")


def get_unfinished(config_files: list[str], result_dir: str) -> list[str]:
    result_files = glob.glob(f"{result_dir}/*.html")
    task_ids = [
        os.path.basename(f).split(".")[0].split("_")[1] for f in result_files
    ]
    unfinished_configs = []
    for config_file in config_files:
        task_id = os.path.basename(config_file).split(".")[0]
        if task_id not in task_ids:
            unfinished_configs.append(config_file)
    return unfinished_configs


def dump_config(args: argparse.Namespace) -> None:
    config_file = Path(args.result_dir) / "config.json"
    if not config_file.exists():
        with open(config_file, "w") as f:
            json.dump(vars(args), f, indent=4)
            logger.info(f"Dump config to {config_file}")


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    args = config()
    args.sleep_after_execution = 2.5
    prepare(args)

    test_config_base_dir = args.test_config_base_dir

    test_file_list = []
    if args.test_idx is not None:
        print(f"Testing on {args.test_idx}")
        for x in args.test_idx.split(","):
            test_file_list.append(os.path.join(test_config_base_dir, f"{x}.json"))
    else:
        print(f"Testing on {args.test_start_idx} to {args.test_end_idx}")
        st_idx = args.test_start_idx
        ed_idx = args.test_end_idx
        for i in range(st_idx, ed_idx):
            test_file_list.append(os.path.join(test_config_base_dir, f"{i}.json"))
    test_file_list = get_unfinished(test_file_list, args.result_dir)
    print(f"Total {len(test_file_list)} tasks left")
    args.render = False
    args.render_screenshot = True
    args.save_trace_enabled = True

    args.current_viewport_only = True
    dump_config(args)

    test(args, test_file_list)
