#!/usr/bin/env bash
# Download the raw file of the grocery source (Hierarchical Sales Data, Mendeley Data, doi:10.17632/njdkntcpc9.1) into
# DIR and check its SHA-256. The file is served by the public file interface of Mendeley Data without login. It is not
# part of this package (terms of use in DATA_NOTICE.md).
#
# Usage: bash scripts/fetch_grocery_data.sh RAW/hierarchical_sales_data
set -euo pipefail
DIR=${1:?usage: fetch_grocery_data.sh DIR}
mkdir -p "$DIR"
curl -sSL -o "$DIR/hierarchical_sales_data.csv" \
  "https://data.mendeley.com/public-files/datasets/njdkntcpc9/files/08bb4f43-6dfa-4995-b268-42fa0690ba6b/file_downloaded"
echo "0dfd4a5bf801bf79ddb5fb1f6bc8d023487c36dd6a2a70b312cdfa9fa6568d83  $DIR/hierarchical_sales_data.csv" | sha256sum -c -
