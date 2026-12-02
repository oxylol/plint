#!/bin/sh
# One step of the model search in a scratch container, never the live one:
#   ./search.sh tables | fund | ml <h> | climb <run> | judge <run> | exam <run>
# Reads the price store and events read-only; writes only under /mnt/storage/plint/stocks-search.
exec docker run --rm --name "stocks-search-$1" --user 1002:1002 \
  -v /opt/plint/apps/stocks:/app:ro -w /app -e PYTHONPATH=/app:/search/lib -e HOME=/tmp \
  -v /mnt/storage/plint/stocks:/cache:ro -v /mnt/storage/plint/stocks-search:/search \
  --cpus 3 --memory 5g plint/stocks:dev python -m stocks.search "$@"
