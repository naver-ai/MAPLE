"""
MAPLE
Copyright (c) 2026-present NAVER Cloud Corp.
SPDX-License-Identifier: Apache-2.0

Meta-plan guided action selection by majority voting (Eq. 7 in the paper).

`evaluate_wo_simulation` asks the voting model V^vote for `n` (= M) independent votes
in a single chat-completion request (n choices) and counts, for every action
candidate, how many votes it received.  The candidate with the most votes is
executed (see run.py).
"""
from typing import Dict, List, Tuple
import os
from openai import OpenAI
from llms.providers.openai_utils import create_chat_completions
import re
import json
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

if os.environ.get("OPENAI_API_BASE") is None:
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
else:
    client = OpenAI(
        base_url=os.environ["OPENAI_API_BASE"],
        api_key=os.environ["OPENAI_API_KEY"]
    )


def evaluate_wo_simulation(
        value_function_prompt,
        action_description_list: List[str],
        action_description2freq_score: Dict,
        models: List[str] = ["gpt-4o-2024-05-13"],
        n: int = 10, 
        num_workers: int = 50,
    ) -> Tuple[Dict[str, float], Dict[str, str]]:
    """
    Args:
        value_function_prompt: Chat messages built by
            `MultimodalCoTPromptConstructor.get_value_function_prompt`
        action_description_list: List of action candidates to vote on
        action_description2freq_score: Candidate -> generation frequency, used as a
            fallback vote when a voting response cannot be parsed
        models: Models to use for voting
        n: Number of voting rounds (M in the paper)
        num_workers: Number of workers for parallel processing

    Returns:
        (votes per candidate, voting rationales per candidate)
    """

    actionstr2scores = {
        action_description: 0 for action_description in action_description_list
    }
    actionstr2reasonings = {
        action_description: [] for action_description in action_description_list
    }

    # NOTE: skip voting when there is only a single candidate (saves API calls)
    if len(action_description_list) == 1:
        return actionstr2scores, actionstr2reasonings

    # new value function (relative eval btw multiple action candidates)
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = []

        # accumulate best action stats for n responses * num_sim
        num_chunks = 1 # NOTE: increasing this might increase API input tokens cost `num_chunks` times
        for _ in range(num_chunks):
            futures.append(executor.submit(
                evaluate_wo_simulation_inner,
                value_function_prompt,
                action_description_list,
                action_description2freq_score,
                actionstr2scores,
                actionstr2reasonings,
                models,
                n // num_chunks
            ))

        for future in tqdm(as_completed(futures), total=len(futures), desc="Evaluating actions"):
            result = future.result()

    return actionstr2scores, actionstr2reasonings

def evaluate_wo_simulation_inner(
        messages,
        action_candidates: List[Dict], # current target actions
        action_description2freq_score: Dict,
        actionstr2scores: Dict,
        actionstr2reasonings: Dict,
        models: list[str],
        n: int = 20,
        top_p: float = 1.0,
        num_chunks: int = 6,
) -> float:
    """
    Run `n` voting rounds and accumulate the votes into `actionstr2scores`
    (and the rationales into `actionstr2reasonings`) in place.

    The voting temperature (tau_e in the paper) is read from the
    VALUE_FUNCTION_TEMPERATURE environment variable.
    """

    all_responses = []
    for model in models:
        response = create_chat_completions(
            client,
            model=model,
            messages=messages,
            max_tokens=1024,
            top_p=top_p,
            n=n // len(models),
            temperature=float(os.environ.get("VALUE_FUNCTION_TEMPERATURE", "1.0")),
            response_format={
                "type": "json_object"
            }
        )
        all_responses.extend(response.choices)

    for r_idx, r in enumerate(all_responses):
        response = r.message.content
        try:
            if "```json" in response:
                response = re.sub(r"^```json(?:\[.*?\])?\s*", "", response.strip(), flags=re.IGNORECASE)
                response = re.sub(r"\s*```$", "", response.strip())
            response = re.sub(r"//.*?$", "", response, flags=re.MULTILINE)

            try:
                response_dict = json.loads(response)
                reasoning = response_dict["reasoning"]
                selected_action_index = int(response_dict["selected_index"])
            except:
                # if the JSON cannot be parsed, try to at least recover `selected_index`
                match = re.search(r'"selected_index"\s*:\s*(\d+)', response)
                assert match, "selected_index not found in fallback parsing selected_index"
                selected_action_index = int(match.group(1))
                reasoning = f"json.loads failed, voted with parsed selected_index. original response was: {response}."

            assert 0 <= selected_action_index < len(action_candidates), "Selected Action candidate index error"
            actionstr2scores[action_candidates[selected_action_index]] += 1
            actionstr2reasonings[action_candidates[selected_action_index]].append(reasoning)
        except Exception as e:
            import traceback
            traceback_error = traceback.format_exc()
            print(f"Error parsing response: {traceback_error}. response: {response}")
            # if not parsed right, default to use frequency-based argmax
            # (mostly happens when the model outputs -1, i.e., judges that no candidate is good)
            best_action_str = max(action_description2freq_score, key=action_description2freq_score.get)
            actionstr2scores[best_action_str] += 1
            actionstr2reasonings[best_action_str].append(f"Voted because of error parsing response during evaluate_simulation_inner: {traceback_error}. original response was: {response}. Instead, This action was picekd due to it was the top-frequent during action candidate generation.")

    return
            
