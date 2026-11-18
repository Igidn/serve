#!/usr/bin/env python3
"""Patch llama.cpp so a separate drafter never inherits the target's tensor split.

The server's ``common_speculative_init_result`` builds the draft model params
from the *target* params, so ``--spec-draft-device`` is ignored and a DFlash2
drafter is loaded with ``-sm tensor``. The meta backend then asserts on a
split-axis-0 node in the draft graph:

    GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0) failed

The fix uses the draft's own params and forces layer split. A pinned drafter
lands on one device; an unpinned one is layer-split across the visible GPUs.
This is safe for DFlash2 (it shares output.weight and cannot be tensor-split)
and does not touch the MTP path, which creates its draft context from the
target model itself.

Usage: python scripts/patch_llamacpp_dflash_tensor.py <llama.cpp checkout>
"""

from __future__ import annotations

import sys
from pathlib import Path

ANCHOR = """    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;"""

REPLACEMENT = """    std::string model_path;
    if (has_draft) {
        // A separate drafter must not inherit the target's tensor split:
        // DFlash2 shares output.weight and the meta backend asserts on
        // split-axis-0 nodes in the draft graph. Use the draft's own device
        // list and layer split; a pinned drafter naturally lands on one GPU.
        common_params draft_params = common_base_params_to_speculative(params);
        draft_params.split_mode = LLAMA_SPLIT_MODE_LAYER;
        mparams = common_model_params_to_llama(draft_params);

        model_path = params.speculative.draft.mparams.path;"""


def main() -> None:
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.cwd()
    path = root / "common" / "speculative.cpp"
    text = path.read_text()
    if REPLACEMENT in text:
        print(f"already patched: {path}")
        return
    if ANCHOR not in text:
        raise SystemExit(
            f"patch anchor not found in {path}; the llama.cpp version changed"
        )
    path.write_text(text.replace(ANCHOR, REPLACEMENT, 1))
    print(f"patched {path}")


if __name__ == "__main__":
    main()