#!/bin/bash
# MAPLE
# Copyright (c) 2026-present NAVER Cloud Corp.
# SPDX-License-Identifier: Apache-2.0
#
# (Re-)generate the login cookies in ./.auth
#   bash prepare.sh                # all sites
#   bash prepare.sh classifieds    # a single site
mkdir -p ./.auth
if [ $# -eq 0 ]; then
    python3 -m browser_env.auto_login
else
    python3 -m browser_env.auto_login --site_list "$@"
fi
