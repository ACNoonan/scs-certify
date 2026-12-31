#!/usr/bin/env bash
set -euxo pipefail

cargo install --no-track --locked --verbose --root "${PREFIX}" --path . --bin scs-certify
