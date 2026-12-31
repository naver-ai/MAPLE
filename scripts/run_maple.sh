#!/bin/bash
# MAPLE
# Copyright (c) 2026-present NAVER Cloud Corp.
# SPDX-License-Identifier: Apache-2.0
#
# Run MAPLE on one VisualWebArena website with the setting of Table 1.
#
#   bash scripts/run_maple.sh <classifieds|reddit|shopping> [start_idx]
#
# Run it from the repository root after `source env.sh`.
# The script can be re-run at any time: finished tasks (those that already have a
# render_<task_id>.html file in the result directory) are skipped.
#
# Optional environment variables:
#   RESULT_DIR                  result directory            (default: results/maple_<site>)
#   META_PLAN_DIR               meta-plan cache directory   (default: meta_plans/<site>; generated meta-plans are stored
#                                                            here and reused; point it to an empty directory to re-generate them)
#   VALUE_FUNCTION_TEMPERATURE  voting temperature tau_e    (default: 1.0)
#   BATCH_SIZE                  number of tasks between two environment resets (default: 5)

SITE=$1
START_IDX=${2:-0}

if [[ "$SITE" != "classifieds" && "$SITE" != "reddit" && "$SITE" != "shopping" ]]; then
    echo "usage: bash scripts/run_maple.sh <classifieds|reddit|shopping> [start_idx]"
    exit 1
fi
for v in OPENAI_API_KEY HOSTNAME DATASET CLASSIFIEDS CLASSIFIEDS_RESET_TOKEN SHOPPING REDDIT WIKIPEDIA HOMEPAGE; do
    if [ -z "${!v}" ]; then
        echo "environment variable $v is not set. Did you run \`source env.sh\`?"
        exit 1
    fi
done

# ----------------------------------------------------------------------------
# Hyperparameters (Sec. 4, "Implementation details")
# ----------------------------------------------------------------------------
model="gpt-4o-2024-05-13"        # policy model, meta-policy model and voting model
max_steps=30                     # maximum number of time steps
num_max_action_outputs=20        # N    : number of sampled action candidates per step
branching_factor=5               # top-5: most frequent unique candidates passed to action selection
num_of_scoring=20                # M    : number of voting rounds per step
temperature=1.0                  # tau_g: temperature of the policy model
top_p=0.95                       # nucleus sampling of the policy model
export VALUE_FUNCTION_TEMPERATURE=${VALUE_FUNCTION_TEMPERATURE:-1.0}   # tau_e: temperature of the voting model

# ----------------------------------------------------------------------------
# Site-specific setting
# ----------------------------------------------------------------------------
instruction_path="agent/prompts/jsons/maple_${SITE}.json"
test_config_base_dir="config_files/vwa/test_${SITE}"
case $SITE in
    # whether the meta-policy model also sees the screenshot of the initial page
    classifieds) meta_plan_screenshot_flag="--use_curr_screenshot_for_overall_policy" ;;
    reddit)      meta_plan_screenshot_flag="--use_curr_screenshot_for_overall_policy" ;;
    shopping)    meta_plan_screenshot_flag="" ;;
esac

result_dir=${RESULT_DIR:-"results/maple_${SITE}"}
meta_plan_dir=${META_PLAN_DIR:-"meta_plans/${SITE}"}
# how many tasks to run before resetting the environment
batch_size=${BATCH_SIZE:-5}

if [ ! -f "${test_config_base_dir}/0.json" ]; then
    echo "${test_config_base_dir}/0.json not found. Run \`python scripts/generate_test_data.py\` first."
    exit 1
fi

start_idx=$START_IDX
end_idx=$((start_idx + batch_size))
max_idx=$(ls -1 ${test_config_base_dir}/*.json \
  | sed 's/.*\///; s/\.json$//' \
  | sort -n \
  | tail -1)
if [ $end_idx -gt $max_idx ]; then
    end_idx=$((max_idx+1))
fi

mkdir -p $result_dir
echo "site=${SITE} | tasks ${start_idx}..${max_idx} | result_dir=${result_dir} | meta_plan_dir=${meta_plan_dir} | tau_e=${VALUE_FUNCTION_TEMPERATURE}"

while [ $start_idx -le $max_idx ]
do
    # skip the batch (and its environment reset) if all of its tasks are already finished
    all_done=1
    for ((i=start_idx; i<end_idx; i++)); do
        if [ ! -f "${result_dir}/render_${i}.html" ]; then all_done=0; break; fi
    done

    if [ $all_done -eq 0 ]; then
        # reset the website to its initial state, then renew the login cookies
        bash scripts/reset_env.sh $SITE
        bash prepare.sh $SITE

        python -u run.py \
            --instruction_path $instruction_path \
            --test_start_idx $start_idx \
            --test_end_idx $end_idx \
            --model $model \
            --agent_type webgpagent \
            --result_dir $result_dir \
            --test_config_base_dir=$test_config_base_dir \
            --overall_policy_gen_result_dir $meta_plan_dir \
            --repeating_action_failure_th 5 \
            --viewport_height 2048 \
            --max_obs_length 3840 \
            --action_set_tag som \
            --observation_type image_som  \
            --top_p $top_p \
            --temperature $temperature \
            --max_steps $max_steps \
            --branching_factor $branching_factor \
            --num_of_scoring $num_of_scoring \
            --use_overall_policy \
            $meta_plan_screenshot_flag \
            --use_all_act_history_overall_policy \
            --num_max_action_outputs ${num_max_action_outputs} |& tee -a "${result_dir}/terminal.log"
    fi

    # Increment the start and end indices by the batch size
    start_idx=$((start_idx + batch_size))
    end_idx=$((end_idx + batch_size))

    # Ensure the end index does not exceed the number of tasks in the final iteration
    if [ $end_idx -gt $max_idx ]; then
        end_idx=$((max_idx+1))
    fi
done

python scripts/score.py $result_dir
