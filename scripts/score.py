"""
MAPLE
Copyright (c) 2026-present NAVER Cloud Corp.
SPDX-License-Identifier: Apache-2.0

Compute the success rate (SR) from one or more result directories.

    python scripts/score.py results/maple_classifieds results/maple_reddit results/maple_shopping

The [Result] (PASS|FAIL) lines of the log files listed in <result_dir>/log_files.txt
are parsed. If a task appears several times (e.g., it was re-run), its LAST result
is used. Tasks without a result (not run yet, or crashed) are reported and counted
as failures in the "SR" column.
"""
import argparse
import glob
import json
import os
import re


def parse_result(line):
    match = re.search(r"\[Result\] \((FAIL|PASS)\) .*/(\d+)\.json", line)
    if match:
        return match.group(1), int(match.group(2))
    return None, None


def load_results(result_dir):
    """task_id -> PASS/FAIL, keeping the LAST occurrence across the log files."""
    log_files_path = os.path.join(result_dir, "log_files.txt")
    if not os.path.exists(log_files_path):
        raise FileNotFoundError(f"{log_files_path} not found")
    with open(log_files_path, "r") as f:
        log_files = [el.strip() for el in f.readlines() if el.strip()]
    results = {}
    for log_file in log_files:
        try:
            with open(log_file, "r", errors="ignore") as f:
                for line in f:
                    result, task_idx = parse_result(line)
                    if result is not None:
                        results[task_idx] = result
        except FileNotFoundError:
            print(f"  WARNING: missing log file {log_file} (run this script from the repository root)")
    return results


def get_config_dir(result_dir, override=None):
    if override:
        return override
    config_path = os.path.join(result_dir, "config.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            return json.load(f).get("test_config_base_dir")
    return None


def get_all_task_ids(config_dir):
    if not config_dir or not os.path.isdir(config_dir):
        return None
    ids = []
    for path in glob.glob(os.path.join(config_dir, "*.json")):
        name = os.path.basename(path)[: -len(".json")]
        if name.isdigit():
            ids.append(int(name))
    return sorted(ids)


def get_difficulty(config_dir, task_id):
    try:
        with open(os.path.join(config_dir, f"{task_id}.json")) as f:
            d = json.load(f).get("reasoning_difficulty")
        return "medium" if d == "mediun" else d
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dirs", nargs="+")
    parser.add_argument("--config_dir", default=None, help="override the task config dir (default: test_config_base_dir of <result_dir>/config.json)")
    parser.add_argument("--by_difficulty", action="store_true", help="also report the SR per reasoning difficulty")
    args = parser.parse_args()

    total_pass = total_tasks = 0
    for result_dir in args.result_dirs:
        result_dir = result_dir.rstrip("/")
        results = load_results(result_dir)
        config_dir = get_config_dir(result_dir, args.config_dir)
        all_ids = get_all_task_ids(config_dir)
        if all_ids is None:
            print(f"  WARNING: task config dir {config_dir} not found; using the finished tasks as the denominator")
            all_ids = sorted(results)
        num_pass = sum(1 for t in all_ids if results.get(t) == "PASS")
        num_fail = sum(1 for t in all_ids if results.get(t) == "FAIL")
        missing = [t for t in all_ids if t not in results]
        num_tasks = len(all_ids)
        total_pass += num_pass
        total_tasks += num_tasks

        print(f"== {result_dir}")
        print(f"   tasks: {num_tasks} | PASS: {num_pass} | FAIL: {num_fail} | no result: {len(missing)}")
        if num_tasks:
            print(f"   SR: {100.0 * num_pass / num_tasks:.1f}% ({num_pass}/{num_tasks})")
        if missing:
            finished = num_pass + num_fail
            if finished:
                print(f"   SR over finished tasks only: {100.0 * num_pass / finished:.1f}% ({num_pass}/{finished})")
            print(f"   tasks without a result ({len(missing)}): {missing}")
        if args.by_difficulty and config_dir:
            buckets = {}
            for t in all_ids:
                d = get_difficulty(config_dir, t)
                p, n = buckets.get(d, (0, 0))
                buckets[d] = (p + (results.get(t) == "PASS"), n + 1)
            for d in ["easy", "medium", "hard"]:
                if d in buckets:
                    p, n = buckets[d]
                    print(f"   reasoning difficulty {d:<6}: {100.0 * p / n:.1f}% ({p}/{n})")

    if len(args.result_dirs) > 1 and total_tasks:
        print(f"== Total SR: {100.0 * total_pass / total_tasks:.1f}% ({total_pass}/{total_tasks})")


if __name__ == "__main__":
    main()
