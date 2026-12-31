"""
MAPLE
Copyright (c) 2026-present NAVER Cloud Corp.
SPDX-License-Identifier: Apache-2.0

Modified from https://github.com/kohjingyu/search-agents/blob/7c35ac9eb7fda663d821449efdfd44d360fd0e18/scripts/generate_test_data.py

Replace the website placeholders with the website domains from the environment
variables and generate one config file per task.

    python scripts/generate_test_data.py

creates config_files/vwa/test_{classifieds,reddit,shopping}/<task_id>.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from browser_env.env_config import *


def main() -> None:
    DATASET = os.environ["DATASET"]
    if DATASET != "visualwebarena":
        raise ValueError(f"Dataset not implemented: {DATASET}")

    print("DATASET: visualwebarena")
    print(f"CLASSIFIEDS: {CLASSIFIEDS}")
    print(f"REDDIT: {REDDIT}")
    print(f"SHOPPING: {SHOPPING}")
    inp_paths = [
        "config_files/vwa/test_classifieds.raw.json",
        "config_files/vwa/test_shopping.raw.json",
        "config_files/vwa/test_reddit.raw.json",
    ]
    replace_map = {
        "__REDDIT__": REDDIT,
        "__SHOPPING__": SHOPPING,
        "__WIKIPEDIA__": WIKIPEDIA,
        "__CLASSIFIEDS__": CLASSIFIEDS,
    }

    for inp_path in inp_paths:
        output_dir = inp_path.replace(".raw.json", "")
        os.makedirs(output_dir, exist_ok=True)
        with open(inp_path, "r") as f:
            raw = f.read()
        for k, v in replace_map.items():
            raw = raw.replace(k, v)

        with open(inp_path.replace(".raw", ""), "w") as f:
            f.write(raw)
        data = json.loads(raw)
        for idx, item in enumerate(data):
            with open(os.path.join(output_dir, f"{idx}.json"), "w") as f:
                json.dump(item, f, indent=2)
        print(f"{output_dir}: {len(data)} tasks")


if __name__ == "__main__":
    main()
