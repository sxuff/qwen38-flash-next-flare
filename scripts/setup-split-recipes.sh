#!/usr/bin/env bash
# Build the two pinned source trees against the recipes repository's lock.
set -euo pipefail
. "$(dirname "$0")/config.sh"
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$HOME/.local/bin:$PATH
[ -n "$RECIPES_COMMIT" ]
[ "$(git -C "$FLARE_SRC" rev-parse HEAD)" = "$FLARE_COMMIT" ]
if [ ! -d "$RECIPES_SRC/.git" ]; then
  git clone "$RECIPES_REPO" "$RECIPES_SRC"
fi
if [ "$(git -C "$RECIPES_SRC" rev-parse HEAD)" != "$RECIPES_COMMIT" ]; then
  [ -z "$(git -C "$RECIPES_SRC" status --porcelain)" ] || { echo 'Recipes checkout has local changes' >&2; exit 1; }
  git -C "$RECIPES_SRC" checkout --detach "$RECIPES_COMMIT"
fi
apply_patch() {
  local dir=$1 patch="$RECIPE_DIR/$PATCH_DIR/$2"
  if git -C "$dir" apply --check "$patch"; then git -C "$dir" apply "$patch"
  else git -C "$dir" apply --reverse --check "$patch"; fi
}
apply_patch "$FLARE_SRC" core-prefill-priority.patch
apply_patch "$FLARE_SRC" core-cold-checkpoint-prior.patch
apply_patch "$FLARE_SRC" core-spec-width-by-batch.patch
apply_patch "$RECIPES_SRC" recipes-topk-range.patch

# Ignore the lock's core Git source, not its preparation dependencies.
# The local core and Heliopause must be from the same pin as the Rust binary.
work=$(mktemp -d)
trap 'rm -f "$work/requirements.txt" "$work/build.txt"; rmdir "$work"' EXIT
uv export --project "$RECIPES_SRC" --frozen --format requirements-txt --no-emit-project \
  --no-emit-package ignition --no-emit-package flare-heliopause --output-file "$work/requirements.txt" >/dev/null
# FlashInfer's build needs packaging.licenses. Read the exact Torch wheel URLs
# from the lock so generic packages continue to resolve exclusively on PyPI.
python3.12 "$RECIPE_DIR/scripts/pin-split-wheels.py" "$RECIPES_SRC/uv.lock" "$work/requirements.txt"
printf '%s\n' 'packaging==26.3' 'setuptools==80.9.0' > "$work/build.txt"
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-180} UV_HTTP_RETRIES=${UV_HTTP_RETRIES:-5} UV_CONCURRENT_DOWNLOADS=${UV_CONCURRENT_DOWNLOADS:-4}
cd "$FLARE_SRC"
uv venv --allow-existing --python 3.12 .venv
uv pip sync --python .venv/bin/python --build-constraints "$work/build.txt" \
  --index-url https://pypi.org/simple "$work/requirements.txt"
uv pip install --python .venv/bin/python --build-constraints "$work/build.txt" --no-deps \
  -e "$FLARE_SRC" "$FLARE_SRC/heliopause" -e "$RECIPES_SRC"
CUDA_VISIBLE_DEVICES='' .venv/bin/python -c 'import importlib.metadata as m, flare_heliopause, hyperflare_recipes; assert m.version("transformers") == "5.23.0"'
CUDA_VISIBLE_DEVICES='' ignition_export qwen3.8-flash --help >/dev/null
cargo build --locked --release --manifest-path "$FLARE_CLI_DIR/Cargo.toml"
echo "Built $("$FLARE_BIN" --version) at $FLARE_COMMIT with recipes $RECIPES_COMMIT"
