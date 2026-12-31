"""
Copied from https://github.com/kohjingyu/search-agents/blob/7c35ac9eb7fda663d821449efdfd44d360fd0e18/environment_docker/webarena-homepage/app.py
"""
from flask import Flask, render_template

app = Flask(__name__)


@app.route("/")
def index() -> str:
    return render_template("index.html")


@app.route("/scratchpad.html")
def scratchpad() -> str:
    return render_template("scratchpad.html")


@app.route("/calculator.html")
def calculator() -> str:
    return render_template("calculator.html")


@app.route("/password.html")
def password() -> str:
    return render_template("password.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=4399)
