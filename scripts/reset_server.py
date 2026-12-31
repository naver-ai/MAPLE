"""
MAPLE
Copyright (c) 2026-present NAVER Cloud Corp.
SPDX-License-Identifier: Apache-2.0

Tiny REST server that triggers a reset of the Reddit / Shopping docker containers.

Only needed when the websites are hosted on a DIFFERENT machine than the one that
runs the agent (RESET_MODE=remote). Run it ON THE MACHINE THAT HOSTS THE DOCKER
CONTAINERS, from the repository root:

    pip install flask
    HOSTNAME=<your-server-hostname> python scripts/reset_server.py --port 5050

The agent machine then calls (see scripts/reset_env.sh):
    curl -X POST http://<your-server-hostname>:5050/reset_reddit
    curl -X POST http://<your-server-hostname>:5050/reset_shopping

WARNING: there is no authentication. Only run it inside a trusted network.
"""
import argparse
import os
import subprocess

from flask import Flask

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)


@app.route("/reset_reddit", methods=["POST"])
def reset_reddit():
    subprocess.Popen(["/bin/bash", os.path.join(SCRIPT_DIR, "reset_reddit.sh")])
    return "Reddit reset triggered", 200


@app.route("/reset_shopping", methods=["POST"])
def reset_shopping():
    subprocess.Popen(
        ["/bin/bash", os.path.join(SCRIPT_DIR, "reset_shopping.sh"), os.environ["HOSTNAME"]]
    )
    return "Shopping reset triggered", 200


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5050)
    args = parser.parse_args()
    assert os.environ.get("HOSTNAME"), "Please set HOSTNAME to the public host name / IP of this server"
    app.run(host="0.0.0.0", port=args.port)
