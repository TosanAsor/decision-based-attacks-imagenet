#!/usr/bin/env bash
# Fetches the authors' SurFree implementation (not redistributed in this repo)
# and places the files where harness.py expects them.
set -e
if [ ! -d SurFree ]; then
  git clone https://github.com/t-maho/SurFree.git
fi
mkdir -p surfree_src/utils
cp SurFree/surfree.py surfree_src/surfree.py
cp -r SurFree/utils/. surfree_src/utils/
touch surfree_src/utils/__init__.py
echo "SurFree code ready in surfree_src/"
