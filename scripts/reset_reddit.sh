#!/bin/bash
# MAPLE
# Copyright (c) 2026-present NAVER Cloud Corp.
# SPDX-License-Identifier: Apache-2.0
#
### Performs a full reset of the Reddit (Postmill) environment.
### Run this ON THE MACHINE THAT HOSTS THE DOCKER CONTAINER.
DOCKER=${DOCKER:-docker}
CONTAINER_NAME="forum"

$DOCKER stop $CONTAINER_NAME
$DOCKER rm -f $CONTAINER_NAME
$DOCKER run --name $CONTAINER_NAME -p 9999:80 -d postmill-populated-exposed-withimg
echo "finished reset reddit"
