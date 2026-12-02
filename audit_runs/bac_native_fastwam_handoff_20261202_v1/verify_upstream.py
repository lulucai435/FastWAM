"""Replay the pinned BAC author's ACS, BUA and runtime on both FastWAM banks on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from build_banks import FROZEN_BANK_SHA, FROZEN_PROTOCOL_SHA


AUDITS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AUDITS / "bac_transfer_verification_20261129_v1"))
from check_author_flags import upstream_function


def frozen_json(path, expected_sha):
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == expected_sha, path
    return json.loads(data)


def verify_bank(variant, bank, source, historical, quotas, solve, select, loader, flags):
    layers = [(f"decoder.layers.{i}", None) for i in range(30)]
    keys = [f"{layer}_{suffix}" for layer, _ in layers for suffix in ("sa_block", "mha_block", "ff_block")]
    assert bank["variant"] == variant and bank["force_terminal"] is False
    assert bank["updates_per_layer"] == quotas and bank["top_k"] == 5
    assert set(bank["by_task"]) == set(historical["by_task"]) and len(bank["by_task"]) == 50

    with TemporaryDirectory() as temp:
        files = []
        # The official loader takes a single num_caches value as a filename tag.
        # Use the first layer's quota only for that tag. Each pickle contains the
        # author's actual DP solution at that branch's quota (including 4s for native97).
        filename_quota = quotas[0]
        for layer, _ in layers:
            for branch in (1, 2, 3):
                name = f"{layer}.dropout{branch}"
                folder = Path(temp) / name
                folder.mkdir()
                files.append(folder / f"optimal_steps_{name}_{filename_quota}_cosine.pkl")

        for task, entry in sorted(bank["by_task"].items()):
            label = (variant, task)
            stats = source / "calibration/tasks" / task / "STATISTICS.npz"
            expected_sha = historical["by_task"][task]["statistics_sha256"]
            assert hashlib.sha256(stats.read_bytes()).hexdigest() == entry["statistics_sha256"] == expected_sha, label
            with np.load(stats, allow_pickle=False) as arrays:
                cosine, l1 = arrays["cosine"], arrays["l1"]
            raw_mask, mask = np.asarray(entry["raw_mask"]), np.asarray(entry["mask"])
            assert raw_mask.dtype == mask.dtype == np.bool_ and raw_mask.shape == mask.shape == (10, 90), label
            assert cosine.shape == (90, 10, 10) and l1.shape == (90,), label
            fresh_raw, fresh_post = ~raw_mask, ~mask
            for branch, path in enumerate(files):
                steps = solve(SimpleNamespace(similarity_matrix=cosine[branch], metric="cosine"), quotas[branch // 3])
                assert steps == np.flatnonzero(fresh_raw[:, branch]).tolist(), (*label, "ACS", keys[branch])
                path.write_bytes(pickle.dumps(steps))

            selected = [key for key, _ in select(dict(zip(keys, l1)), 5)]
            assert sorted(keys.index(key) for key in selected) == sorted(entry["selected_blocks"]), (*label, "BUA selection")
            cache = {"mode": "optimal", "num_bu_blocks": 5, "bu_blocks": selected}
            loader(cache, layers, temp, filename_quota, "cosine")
            assert set(cache["block_steps"]) == set(keys), label
            for branch, key in enumerate(keys):
                assert cache["block_steps"][key] == np.flatnonzero(fresh_post[:, branch]).tolist(), (*label, "BUA", key)
            for step in range(10):
                flags(cache, step)
                assert [cache["should_cache"][key] for key in keys] == fresh_post[step].tolist(), (*label, "flags", step)
            # Both generated banks have a nonempty schedule for every branch.
            # Probe the author's literal index 99 separately from the 10-step plan.
            flags(cache, 99)
            assert all(cache["should_cache"][key] for key in keys), (*label, "flags", 99)

    n = len(bank["by_task"]) * len(keys)
    print(f"{variant}: 50 tasks, {n} ACS lists, 50 BUA selections, {n} post-BUA lists, "
          f"{10*n} flags at steps 0..9, {n} flags at index 99 matched.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank-dir", type=Path, required=True, help="parent of native_min/ and native97/")
    parser.add_argument("--source-dir", type=Path, default=AUDITS / "full_bac50_sr_20261125_v1",
                        help="frozen calibration protocol, original bank and task statistics")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so the Git-blob and schedule checks are active")
    source = args.source_dir
    protocol = frozen_json(source / "CALIBRATION_PROTOCOL.json", FROZEN_PROTOCOL_SHA)
    historical = frozen_json(source / "SCHEDULES.json", FROZEN_BANK_SHA)
    solve = upstream_function("analysis/optimal_cache_scheduler.py", "compute_optimal_steps", "OptimalCacheScheduler")
    select = upstream_function("analysis/bu_block_selection.py", "select_top_error_blocks")
    wrapper = "core/diffusion_cache_wrapper.py"
    loader = upstream_function(wrapper, "_load_block_optimal_steps", "FastDiffusionPolicy")
    flags = upstream_function(wrapper, "_update_cache_flags", "FastDiffusionPolicy")
    for variant, quotas in (("native_min", [1] * 30), ("native97", protocol["updates_per_layer"])):
        bank = json.loads((args.bank_dir / variant / "SCHEDULES.json").read_bytes())
        verify_bank(variant, bank, source, historical, quotas, solve, select, loader, flags)


if __name__ == "__main__":
    main()
