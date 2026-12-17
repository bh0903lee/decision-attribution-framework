#!/usr/bin/env bash
# Download the raw file of the gas-sensor array (UCI Machine Learning Repository, dataset 270, "Gas Sensor Array Drift
# Dataset at Different Concentrations", https://doi.org/10.24432/C5MK6M; CC BY 4.0) into DIR and check its SHA-256. The
# file is not part of this package (DATA_NOTICE.md).
#
# Usage: bash scripts/fetch_gas_data.sh RAW/gas
set -euo pipefail
DIR=${1:?usage: fetch_gas_data.sh DIR}
mkdir -p "$DIR"
curl -sSL -o "$DIR/gas270.zip" \
  "https://archive.ics.uci.edu/static/public/270/gas+sensor+array+drift+dataset+at+different+concentrations.zip"
echo "98fe3a30981a222dd4518fbcc3dddd45d5c0ce9b03ef6dc6fe5cf7a04cfbff5e  $DIR/gas270.zip" | sha256sum -c -
