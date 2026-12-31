# 🍁 MAPLE (EACL 2027 Findings)
Official implementation for "Progress-Aware Action Generation and Selection for Web Agents"

[Joonhyun Jeong](https://bestdeveloper691.github.io/)<sup>1,2</sup>, Gilhyun Nam<sup>2</sup>, [Yeonsung Jung](https://yeonsungjung.github.io)<sup>2</sup>, [Eunho Yang](https://scholar.google.com/citations?user=UWO1mloAAAAJ&hl=en)<sup>2,3</sup><br>

<sup>1</sup> <sub>NAVER Cloud</sub><br />
<sup>2</sup> <sub>KAIST</sub><br />
<sup>3</sup> <sub>AITRICS</sub><br />

![](https://img.shields.io/badge/EACL-2027%20Findings-blue)

**MAPLE** (**M**et**A**-**PL**an guided action generation and s**E**lection) makes a web agent aware of its own progress:

1. **Meta-plan.** A meta-policy model decomposes the task into a sequence of high-level subtasks (the *meta-plan*).
2. **Meta-plan guided action generation.** At every step, the policy model reasons about which subtasks are already
   completed and samples `N` action candidates for the next incomplete subtask.
3. **Meta-plan guided action selection.** A voting model compares the candidates and votes (`M` rounds) for the one that
   most effectively advances the next incomplete subtask. The candidate with the most votes is executed.

This repository reproduces the **VisualWebArena (VWA)** results of MAPLE in **Table 1** of the paper (GPT-4o):

| Method | Classifieds | Reddit | Shopping | Total |
|---|---|---|---|---|
| MAPLE (meta-plan guided action generation + selection) | 32.1 | 26.7 | 36.9 | 33.3 |

Success rate (%) on 234 / 210 / 466 tasks (910 in total).

## 📑 Contents

- [Repository structure](#-repository-structure)
- [Requirements](#-requirements)
- [Step 1. Install](#-step-1-install)
- [Step 2. Set up the VisualWebArena websites](#-step-2-set-up-the-visualwebarena-websites)
- [Step 3. Configure the environment variables](#-step-3-configure-the-environment-variables)
- [Step 4. Generate the task configs and the login cookies](#-step-4-generate-the-task-configs-and-the-login-cookies)
- [Step 5. Run MAPLE](#-step-5-run-maple)
- [Step 6. Compute the success rate](#-step-6-compute-the-success-rate)
- [Experimental setting](#-experimental-setting)
- [Outputs](#-outputs)
- [Notes on reproducibility](#-notes-on-reproducibility)
- [Troubleshooting](#-troubleshooting)
- [Acknowledgements](#-acknowledgements)

## 📁 Repository structure

```
.
├── run.py                       # main loop: meta-plan -> action candidates -> voting -> execute -> evaluate
├── agent/
│   ├── agent.py                 # policy model: samples N action candidates, keeps the top-5 most frequent ones
│   ├── prompts/
│   │   ├── prompt_constructor.py    # builds the three prompts (meta-plan / action generation / voting)
│   │   ├── jsons/maple_{classifieds,reddit,shopping}.json   # prompts + few-shot reasoning examples
│   │   └── som_examples/            # screenshots used by the few-shot examples
│   └── webgpagent/
│       ├── controller.py        # candidate self-refinement (filters out clearly irrelevant candidates)
│       └── voting.py            # majority voting over M rounds
├── llms/                        # OpenAI API wrappers
├── browser_env/                 # VisualWebArena browser environment (Playwright, Set-of-Mark observation)
├── evaluation_harness/          # VisualWebArena evaluators
├── config_files/vwa/*.raw.json  # VisualWebArena tasks
├── meta_plans/{classifieds,reddit,shopping}/<task_id>.json   # meta-plan cache, written by run.py (see "Meta-plan cache")
├── scripts/
│   ├── run_maple.sh             # runs one website end-to-end with the setting of Table 1
│   ├── score.py                 # computes the success rate
│   ├── generate_test_data.py    # creates one config file per task
│   ├── reset_env.sh             # resets a website (called by run_maple.sh)
│   ├── reset_reddit.sh / reset_shopping.sh / reset_server.py
├── prepare.sh                   # (re-)generates the login cookies
├── env.sh.example               # environment variable template
└── environment_docker/          # instructions for hosting the VisualWebArena websites
```

> **Naming.** The code keeps the identifiers that were used for the paper experiments:
> *overall policy* (and *golden sequence* inside the voting prompt) = **meta-plan**,
> *value function prompt* = **voting prompt**, and the agent type `webgpagent` = **MAPLE**.

## 📋 Requirements

| What | Why |
|---|---|
| Linux + Python 3.11 | our experiments were run with Python 3.11.11 |
| OpenAI API key with access to `gpt-4o-2024-05-13` | policy model, meta-policy model, voting model (and the LLM judge of the evaluator) |
| 1 GPU (recommended) | the BLIP-2 captioner (`Salesforce/blip2-flan-t5-xl`) writes the image alt texts of the Set-of-Mark observation and answers the VQA-based evaluations. It runs in half precision on the GPU when CUDA is available (roughly 8 GB of GPU memory) and falls back to the CPU otherwise, which works but is very slow. |
| A machine with Docker that hosts the VWA websites | Classifieds, Shopping, Reddit, Wikipedia and the homepage. The image / data downloads alone are about 200 GB (plus the space of the loaded docker images). It can be the same machine as the one running the agent. |

Budget: on Classifieds, one task takes about 500 seconds and about $1.1 of API cost on average (Table "Resource efficiency"
in the paper, GPT-4o pricing at that time). The three websites are independent, so they can be run in parallel.

## 🔧 Step 1. Install

```shell
conda create -n maple python=3.11 -y
conda activate maple

pip install -r requirements.txt

# browser used by Playwright
playwright install chromium
playwright install-deps chromium     # system libraries (needs sudo); skip if they are already installed

# tokenizer data used by the evaluator
python -m nltk.downloader punkt
```

`requirements.txt` pins the package versions of the environment that was used for our experiments
(`torch==2.0.1`, `transformers==4.49.0`, `openai==1.3.5`, `playwright==1.37.0`, ...).
All commands below must be run **from the repository root**.

## 🌐 Step 2. Set up the VisualWebArena websites

MAPLE is evaluated on the standard, self-hosted VisualWebArena environment. Follow
[`environment_docker/README.md`](environment_docker/README.md) (copied from VisualWebArena) to start the
websites on your server:

| Website | Default port | Needed for |
|---|---|---|
| Classifieds | 9980 | Classifieds tasks |
| Shopping (OneStopShop) | 7770 | Shopping tasks |
| Reddit (Postmill) | 9999 | Reddit tasks |
| Wikipedia (Kiwix) | 8888 | some Shopping / Reddit tasks navigate to it |
| Homepage | 4399 | the agent prompt refers to it |

Notes:

- Use the **externally reachable host name or IP address** of the server (not `localhost`) when you configure the
  Classifieds `docker-compose.yml` and the Shopping base URL. The same address is used in Step 3.
- **Classifieds: the DB must be populated manually after `docker compose up`.** The `mysql` init directory contains
  both `classifieds_restore.sql` (a reset snippet that only updates existing tables) and `osclass_craigslist.sql`
  (the actual dump). MySQL runs the init scripts in alphabetical order, so `classifieds_restore.sql` fails on the
  empty schema and the initialization stops before the dump is loaded. The site comes up but shows no listings, and
  `scripts/generate_test_data.py` / the tasks will not work. Always run the `docker exec classifieds_db mysql ... 'source
  docker-entrypoint-initdb.d/osclass_craigslist.sql'` line of `environment_docker/README.md` (takes a few minutes) and
  check that `http://<your-server-hostname>:9980` lists items before going on.
- Homepage (run on the server; requires `pip install flask`):
  ```shell
  cd environment_docker/webarena-homepage
  YOUR_ACTUAL_HOSTNAME="http://203.0.113.7"     # <- scheme + address of your server, no trailing slash
  perl -pi -e "s|<your-server-hostname>|${YOUR_ACTUAL_HOSTNAME}|g" templates/index.html
  flask run --host=0.0.0.0 --port=4399
  ```
- Check in a browser that `http://<your-server-hostname>:9980`, `:7770`, `:9999`, `:8888` and `:4399` open correctly
  before going on.

## 🔑 Step 3. Configure the environment variables

```shell
cp env.sh.example env.sh
vi env.sh            # set OPENAI_API_KEY, HOSTNAME (= <your-server-hostname>) and RESET_MODE
source env.sh        # do this in every new shell
```

`env.sh` defines:

| Variable | Meaning |
|---|---|
| `OPENAI_API_KEY` | OpenAI API key |
| `OPENAI_API_BASE` | *(optional)* base URL of an OpenAI-compatible gateway (e.g. `https://<your-gateway>/v1`). When set, all OpenAI clients in the code (policy, voting, meta-plan generation, LLM judge) use it instead of `https://api.openai.com/v1`. The gateway must serve the GPT-4o snapshot you pass with `--model` (and `VWA_EVAL_LLM`), and `n=20` sampling. |
| `HOSTNAME` | host name / IP address of the server that hosts the websites. **It must be exported explicitly**: bash pre-sets `HOSTNAME` to the name of the local machine, and the code uses this variable to fill the URLs of the few-shot voting examples. |
| `DATASET` | must be `visualwebarena` |
| `CLASSIFIEDS`, `SHOPPING`, `REDDIT`, `WIKIPEDIA`, `HOMEPAGE` | website URLs (derived from `HOSTNAME`; no trailing slash) |
| `CLASSIFIEDS_RESET_TOKEN` | reset token of the Classifieds site (default of its `docker-compose.yml`) |
| `RESET_MODE` | how Reddit / Shopping are reset between task batches: `local`, `remote` or `none` (see [Environment reset](#environment-reset)) |
| `VALUE_FUNCTION_TEMPERATURE` | *(optional)* voting temperature, default `1.0` |
| `VWA_EVAL_LLM` | *(optional)* LLM judge of the `fuzzy_match` evaluator, default `gpt-4o-2024-05-13` |
| `HF_HOME` | *(optional)* Hugging Face cache directory for the BLIP-2 weights |

## 📂 Step 4. Generate the task configs and the login cookies

```shell
# one config file per task: config_files/vwa/test_{classifieds,reddit,shopping}/<task_id>.json
python scripts/generate_test_data.py
#   -> config_files/vwa/test_classifieds: 234 tasks
#   -> config_files/vwa/test_shopping: 466 tasks
#   -> config_files/vwa/test_reddit: 210 tasks

# log in to the websites and store the cookies in ./.auth
bash prepare.sh
```

Re-run `python scripts/generate_test_data.py` whenever the website URLs change.

## 🚀 Step 5. Run MAPLE

### 5.1 Sanity check on a single task

```shell
python run.py \
    --instruction_path agent/prompts/jsons/maple_classifieds.json \
    --test_config_base_dir config_files/vwa/test_classifieds \
    --overall_policy_gen_result_dir meta_plans/classifieds \
    --result_dir results/debug_classifieds \
    --test_idx 0 \
    --use_overall_policy --use_curr_screenshot_for_overall_policy --use_all_act_history_overall_policy
```

All other arguments default to the setting of the paper. The run should end with a line
`[Result] (PASS) ...` or `[Result] (FAIL) ...`, and `results/debug_classifieds/render_0.html` shows the whole
trajectory (screenshots, meta-plan, vote counts and voting rationales of every step).

### 5.2 Full runs (Table 1)

```shell
bash scripts/run_maple.sh classifieds     # 234 tasks -> results/maple_classifieds
bash scripts/run_maple.sh reddit          # 210 tasks -> results/maple_reddit
bash scripts/run_maple.sh shopping        # 466 tasks -> results/maple_shopping
```

`scripts/run_maple.sh <site> [start_idx]` processes the tasks in batches of 5. Before every batch it resets the
website to its initial state and renews the login cookies, then it runs `run.py` on the batch. At the end it prints the
success rate.

- The three commands are independent and can be run in parallel (e.g., in three `tmux` windows).
- **Do not run two jobs against the same website at the same time**: tasks modify the website state and each job resets
  the website, so the jobs would corrupt each other.
- The script is **resumable**: just run the same command again. Tasks that already have a
  `render_<task_id>.html` file in the result directory are skipped.
- Optional environment variables: `RESULT_DIR`, `META_PLAN_DIR`, `BATCH_SIZE`, `VALUE_FUNCTION_TEMPERATURE`
  (see the header of the script).
- The meta-plan of every task is generated once and cached in `meta_plans/<site>/` (see
  [Meta-plan cache](#meta-plan-cache)); the first run of a website therefore issues one extra meta-policy request per task.

## 📊 Step 6. Compute the success rate

```shell
python scripts/score.py results/maple_classifieds results/maple_reddit results/maple_shopping
```

```
== results/maple_classifieds
   tasks: 234 | PASS: .. | FAIL: .. | no result: 0
   SR: ..% (../234)
...
== Total SR: ..% (../910)
```

- If a task appears several times in the logs (it was re-run), its last result is used.
- Tasks without a result (not run yet, or crashed with an `[Unhandled Error]`) are listed and counted as failures.
  To re-run such tasks, delete their `render_<task_id>.html` files and launch `scripts/run_maple.sh` again.
- `--by_difficulty` additionally reports the success rate per reasoning difficulty (easy / medium / hard).

## 🧪 Experimental setting

### Hyperparameters

Shared by the three websites (`scripts/run_maple.sh`):

| Paper | Value | Where |
|---|---|---|
| Policy / meta-policy / voting model | `gpt-4o-2024-05-13` | `--model` |
| `N` (sampled action candidates per step) | 20 | `--num_max_action_outputs` |
| Candidates passed to action selection | top-5 most frequent unique actions | `--branching_factor` |
| `τ_g`, top-p (policy model) | 1.0, 0.95 | `--temperature`, `--top_p` |
| `M` (voting rounds per step) | 20 | `--num_of_scoring` |
| `τ_e` (voting model) | 1.0 | `VALUE_FUNCTION_TEMPERATURE` |
| Maximum number of steps | 30 | `--max_steps` |
| Early stop on repeated actions | 5 identical actions | `--repeating_action_failure_th` |
| Observation | Set-of-Mark screenshot + element list, viewport 1280x2048, text observation truncated to 3840 tokens | `--observation_type image_som --action_set_tag som --viewport_height 2048 --max_obs_length 3840` |
| Max. output tokens (policy / voting) | 384 / 1024 | `--max_tokens`, `agent/webgpagent/voting.py` |

Website-specific settings:

| | Classifieds | Reddit | Shopping |
|---|---|---|---|
| Prompt file (`agent/prompts/jsons/`) | `maple_classifieds.json` | `maple_reddit.json` | `maple_shopping.json` |
| Number of meta-plan subtasks requested from the meta-policy model | exactly 6 | "appropriate for the complexity of the task, usually between 3-5" | "appropriate for the complexity of the task, usually between 3-5" |
| Meta-policy model also sees the screenshot of the initial page | yes | yes | no |
| Few-shot reasoning examples (action generation / voting) | 3 / 3 | 3 / 3 | 3 / 4 |

### What happens at every step

1. `agent/agent.py` (`WebGPAgent.next_action`): one chat-completion request with `n=20` samples the action
   candidates. Identical parsed actions are merged and the 5 most frequent unique actions are kept.
2. `agent/webgpagent/controller.py` (`select_actions`): one request filters out candidates that are clearly irrelevant
   (self-refinement, as in WebDreamer). If nothing is selected, all candidates are kept.
3. `agent/webgpagent/voting.py` (`evaluate_wo_simulation`): one request with `n=20` asks the voting model for 20
   independent votes (JSON with `reasoning` and `selected_index`). A vote that cannot be parsed is given to the most
   frequently generated candidate. Voting is skipped when only one candidate remains.
4. `run.py`: the candidate with the most votes is executed in the browser.

### Meta-plan cache

`run.py` generates the meta-plan of a task once and stores it as `<meta_plan_dir>/<task_id>.json`
(`--overall_policy_gen_result_dir`, default `meta_plans/<site>` in `scripts/run_maple.sh`); an existing file is loaded
instead of being re-generated, so re-running or resuming a job reuses the meta-plans of the first run. To make the
meta-policy model generate new meta-plans, point `META_PLAN_DIR` to an empty directory (or delete the cached files):

```shell
META_PLAN_DIR=meta_plans_new/classifieds RESULT_DIR=results/maple_classifieds_newplan bash scripts/run_maple.sh classifieds
```

The meta-plan is sampled at temperature 1.0 like the actions, so meta-plans generated in different runs differ.

### Environment reset

Tasks modify the websites (posting, commenting, adding items to the cart, ...), so `scripts/run_maple.sh` resets the
website before every batch of 5 tasks via `scripts/reset_env.sh <site>`:

- **Classifieds** is reset through its REST endpoint (`$CLASSIFIEDS/index.php?page=reset`), from anywhere.
- **Reddit / Shopping** are reset by re-creating their docker containers (`scripts/reset_reddit.sh`,
  `scripts/reset_shopping.sh`), which has to happen on the machine that hosts the containers:
  - `RESET_MODE=local`: the agent runs on that machine; the scripts are executed directly.
    Set `export DOCKER="sudo docker"` if docker needs sudo.
  - `RESET_MODE=remote`: the websites are on another machine. Start the small reset server there once
    (from a copy of this repository):
    ```shell
    pip install flask
    HOSTNAME=<your-server-hostname> python scripts/reset_server.py --port 5050
    ```
    It has no authentication, so only use it inside a trusted network.
  - `RESET_MODE=none`: no reset (not recommended).

A Reddit or Shopping reset takes about 2-3 minutes (the scripts wait until the site is up again).

### Evaluation

Tasks are scored with the VisualWebArena evaluators (`evaluation_harness/`). The `fuzzy_match` evaluator uses an LLM
judge; VisualWebArena's default judge `gpt-4-1106-preview` was used for the experiments in the paper. The default
here is `gpt-4o-2024-05-13`, i.e., the same snapshot as the agent, so that a single model is required. Set
`VWA_EVAL_LLM=gpt-4-1106-preview` to use the original judge if it is still available to you.

## 📦 Outputs

```
results/maple_<site>/
├── render_<task_id>.html   # trajectory: observation + screenshot, meta-plan, vote counts, voting rationales, executed action
├── traces/<task_id>.zip    # Playwright trace (open with `playwright show-trace`)
├── config.json             # arguments of the run
├── log_files.txt           # paths of the log files of this run (read by scripts/score.py)
├── terminal.log            # stdout / stderr
└── error.txt               # stack traces of unhandled errors (if any)
log_files/log_*.log         # [Config file] / [Intent] / [Result] lines
```

## 📝 Notes on reproducibility

- The results are **not deterministic**: both the policy model and the voting model are sampled at temperature 1.0,
  and the OpenAI API itself is not deterministic. Expect the success rate of a website to vary by a few points
  between runs.
- Use the dated snapshot `gpt-4o-2024-05-13`; other GPT-4o snapshots behave differently.
- Keep the environment clean: use the batch-wise reset of `scripts/run_maple.sh` and never share a website between two
  concurrent jobs.
- The meta-plan is one more source of randomness: it is sampled once per task and then cached (`meta_plans/`), so
  runs that share a cache differ only in the action generation / voting, while runs with separate caches also differ
  in the meta-plans.

## 🔍 Troubleshooting

- **`environment variable ... is not set`** — run `source env.sh` in the current shell.
- **The few-shot URLs / task URLs point to the wrong host** — `HOSTNAME` was not exported (bash sets it to the local
  machine name by default). `echo $HOSTNAME` must print the website server address. Re-run
  `python scripts/generate_test_data.py` after fixing it.
- **`config_files/vwa/test_<site>/0.json not found`** — run `python scripts/generate_test_data.py`.
- **Login / cookie errors (`Cookie ... expired`, redirected to a login page)** — run `bash prepare.sh` and check that the
  websites are reachable. After a Shopping reset the site needs a few minutes before logins succeed.
- **Classifieds shows no listings / search returns nothing / `generate_test_data.py` cannot find items** — the DB
  was not populated. The MySQL init scripts run in alphabetical order and `classifieds_restore.sql` aborts before
  `osclass_craigslist.sql` is loaded, so the `source ... osclass_craigslist.sql` step in Step 2 is **required**, not
  optional. Run it (and re-run `bash prepare.sh` afterwards if the cookies were generated against the empty site).
- **Using an OpenAI-compatible gateway** — set `OPENAI_API_BASE` (see Step 3). All clients (policy, voting, meta-plan,
  LLM judge) honor it. Check that the gateway exposes the exact snapshot name you pass with `--model`, otherwise the
  first request fails with a model-not-found error; also check its per-minute request limit, because every step sends
  one `n=20` policy request plus one `n=20` voting request.
- **The Classifieds reset stops working (MySQL foreign-key error 1451 in the reset response)** — this can happen after
  tasks that post comments. Prepending `SET FOREIGN_KEY_CHECKS=0;` to `classifieds_restore.sql` inside the Classifieds
  web container fixed it in our setup.
- **OpenAI rate limits** — every step issues requests with `n=20`. Requests are retried with exponential backoff
  (up to 10 times); a task that still fails is retried up to 5 times and otherwise reported as `[Unhandled Error]`
  (re-run it as described in Step 6).
- **A task hangs on a very long page** — some pages have extremely long observations; tokenizing them for truncation can
  take minutes. The run continues afterwards.
- **BLIP-2 download** — the first run downloads the `Salesforce/blip2-flan-t5-xl` weights from Hugging Face. Set
  `HF_HOME` if your home directory is small.

## 🙏 Acknowledgements

We gratefully acknowledge the following projects, which our work builds upon:

- [search-agents](https://github.com/kohjingyu/search-agents) – the code base this repository is built on top of.
- [VisualWebArena](https://github.com/web-arena-x/visualwebarena) and [WebArena](https://github.com/web-arena-x/webarena) – for the benchmark, the browser environment and the evaluators.
- [WebDreamer](https://github.com/OSU-NLP-Group/WebDreamer) – for the candidate self-refinement prompt
  (`agent/webgpagent/controller.py`, included with permission from the first author of WebDreamer).
  If you use this component, please also cite the WebDreamer paper:

  ```bibtex
  @article{Gu2025WebDreamer,
    author    = {Yu Gu and Kai Zhang and Yuting Ning and Boyuan Zheng and Boyu Gou and Tianci Xue and Cheng Chang and Sanjari Srivastava and Yanan Xie and Peng Qi and Huan Sun and Yu Su},
    title     = {Is Your LLM Secretly a World Model of the Internet? Model-Based Planning for Web Agents},
    journal   = {Transactions on Machine Learning Research},
    year      = {2025}
  }
  ```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for the full license text.
This project contains third-party components under separate license terms. See [NOTICE](NOTICE) for details.

```
MAPLE
Copyright (c) 2026-present NAVER Cloud Corp.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```
