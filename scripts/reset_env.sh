#!/bin/bash
# MAPLE
# Copyright (c) 2026-present NAVER Cloud Corp.
# SPDX-License-Identifier: Apache-2.0
#
# Reset one VisualWebArena website to its initial state and wait until it is ready.
#
#   bash scripts/reset_env.sh classifieds|reddit|shopping
#
# Classifieds is always reset through its built-in REST endpoint.
# Reddit / Shopping are reset according to $RESET_MODE (see env.sh.example):
#   local  : run scripts/reset_{reddit,shopping}.sh on this machine
#   remote : ask scripts/reset_server.py running on the website host
#   none   : skip
SITE=$1
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESET_MODE=${RESET_MODE:-local}
RESET_SERVER_PORT=${RESET_SERVER_PORT:-5050}

case $SITE in
    classifieds)
        # The classifieds reset is quick.
        curl -X POST "${CLASSIFIEDS}/index.php?page=reset" -d "token=${CLASSIFIEDS_RESET_TOKEN}"
        ;;
    reddit)
        case $RESET_MODE in
            local)  bash "${SCRIPT_DIR}/reset_reddit.sh" ;;
            remote) curl -X POST "http://${HOSTNAME}:${RESET_SERVER_PORT}/reset_reddit" ;;
            none)   echo "[reset_env] RESET_MODE=none: skip reddit reset"; exit 0 ;;
            *)      echo "[reset_env] unknown RESET_MODE: $RESET_MODE"; exit 1 ;;
        esac
        # wait for the forum to come back
        sleep 120
        ;;
    shopping)
        case $RESET_MODE in
            local)  bash "${SCRIPT_DIR}/reset_shopping.sh" "${HOSTNAME}"; sleep 30 ;;
            remote) curl -X POST "http://${HOSTNAME}:${RESET_SERVER_PORT}/reset_shopping"; sleep 150 ;;
            none)   echo "[reset_env] RESET_MODE=none: skip shopping reset"; exit 0 ;;
            *)      echo "[reset_env] unknown RESET_MODE: $RESET_MODE"; exit 1 ;;
        esac
        ;;
    *)
        echo "usage: bash scripts/reset_env.sh classifieds|reddit|shopping"; exit 1
        ;;
esac
