"""
Copied from https://github.com/kohjingyu/search-agents/blob/7c35ac9eb7fda663d821449efdfd44d360fd0e18/browser_env/trajectory.py
"""
from typing import Union

from .actions import Action
from .utils import StateInfo

Trajectory = list[Union[StateInfo, Action]]
