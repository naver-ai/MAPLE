#!/bin/bash
# MAPLE
# Copyright (c) 2026-present NAVER Cloud Corp.
# SPDX-License-Identifier: Apache-2.0
#
### Performs a full reset of the Shopping (OneStopShop) environment.
### Run this ON THE MACHINE THAT HOSTS THE DOCKER CONTAINER.
### Note: this takes a while (~2 minutes).
###
### Usage: bash scripts/reset_shopping.sh <your-server-hostname>
DOCKER=${DOCKER:-docker}
CONTAINER_NAME="shopping"
SERVER_HOSTNAME=${1:-${HOSTNAME}}

$DOCKER stop $CONTAINER_NAME
$DOCKER rm -f $CONTAINER_NAME
$DOCKER run --name $CONTAINER_NAME -p 7770:80 -d shopping_final_0712
# wait ~1 min for all services to start
echo "waiting 1 min for all shopping services to start"
sleep 60

$DOCKER exec shopping /var/www/magento2/bin/magento setup:store-config:set --base-url="http://${SERVER_HOSTNAME}:7770" # no trailing slash
$DOCKER exec shopping mysql -u magentouser -pMyPassword magentodb -e "UPDATE core_config_data SET value=\"http://${SERVER_HOSTNAME}:7770/\" WHERE path = \"web/secure/base_url\";"
$DOCKER exec shopping /var/www/magento2/bin/magento cache:flush

# Disable re-indexing of products
$DOCKER exec shopping /var/www/magento2/bin/magento indexer:set-mode schedule catalogrule_product
$DOCKER exec shopping /var/www/magento2/bin/magento indexer:set-mode schedule catalogrule_rule
$DOCKER exec shopping /var/www/magento2/bin/magento indexer:set-mode schedule catalogsearch_fulltext
$DOCKER exec shopping /var/www/magento2/bin/magento indexer:set-mode schedule catalog_category_product
$DOCKER exec shopping /var/www/magento2/bin/magento indexer:set-mode schedule customer_grid
$DOCKER exec shopping /var/www/magento2/bin/magento indexer:set-mode schedule design_config_grid
$DOCKER exec shopping /var/www/magento2/bin/magento indexer:set-mode schedule inventory
$DOCKER exec shopping /var/www/magento2/bin/magento indexer:set-mode schedule catalog_product_category
$DOCKER exec shopping /var/www/magento2/bin/magento indexer:set-mode schedule catalog_product_attribute
$DOCKER exec shopping /var/www/magento2/bin/magento indexer:set-mode schedule catalog_product_price
$DOCKER exec shopping /var/www/magento2/bin/magento indexer:set-mode schedule cataloginventory_stock
echo "finished reset shopping"
