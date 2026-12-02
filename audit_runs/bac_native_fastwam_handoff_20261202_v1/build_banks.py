"""Build or verify two literal 10-step FastWAM BAC schedule banks, CPU only."""
import argparse
from pathlib import Path
import sys

import numpy as np


FROZEN_PROTOCOL_SHA = "6b4ca372a4f93be30d4afe2a7f4fda987d58bb33e029a5d8bf9c74009868e2ca"
FROZEN_BANK_SHA = "6748086cd2e423ec59167e97bf360c367fc2e1059881f4f989a27030dd488ba5"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="directory containing full_bac_20261021_v1 and full_bac50_sr_20261125_v1")
    parser.add_argument("--source-dir", type=Path, help="frozen calibration files (defaults to full_bac50_sr_20261125_v1)")
    parser.add_argument("--output-dir", type=Path, required=True, help="parent directory of the two schedule banks")
    parser.add_argument("--check", action="store_true", help="rebuild in memory and compare with both existing outputs")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run Python without -O so the calibration and workload assertions run")

    historical = args.audit_root.resolve() / "full_bac50_sr_20261125_v1"
    sys.path[:0] = [str(historical / "calibration"), str(historical)]
    from collect import KINDS, digest, make_schedule, read, sha, validate_stats, write
    from bac_schedule import schedule
    from bac_workload import workload_for_arm

    source = args.source_dir or historical
    assert sha(source / "CALIBRATION_PROTOCOL.json") == FROZEN_PROTOCOL_SHA, "calibration protocol hash mismatch"
    assert sha(source / "SCHEDULES.json") == FROZEN_BANK_SHA, "source bank hash mismatch"
    protocol = read(source / "CALIBRATION_PROTOCOL.json")
    frozen = read(source / "SCHEDULES.json")
    tasks = protocol["tasks"]
    assert len(tasks) == len(set(tasks)) == 50 and set(tasks) == set(frozen["by_task"])
    assert tuple(protocol["branch_order"]) == KINDS and protocol["top_k"] == 5
    quotas = protocol["updates_per_layer"]
    assert (len(quotas), quotas.count(3), quotas.count(4)) == (30, 23, 7)

    banks = {}
    for name, counts in (("native_min", [1] * 30), ("native97", quotas)):
        rule = dict(variant=name, updates_per_layer=counts, force_terminal=False, top_k=5,
                    source_bank_sha256=FROZEN_BANK_SHA, source_calibration_protocol_sha256=FROZEN_PROTOCOL_SHA)
        banks[name] = dict(**rule, by_task={}, inputs_sha256=frozen["inputs_sha256"],
                           cohort_sha256=frozen["cohort_sha256"], schedule_rule_sha256=digest(rule),
                           protocol_sha256=FROZEN_PROTOCOL_SHA)

    for task in tasks:
        reference = frozen["by_task"][task]
        stats = source / "calibration" / "tasks" / task / "STATISTICS.npz"
        assert sha(stats) == reference["statistics_sha256"], f"{task}: statistics hash mismatch"
        assert (reference["episodes"], reference["states"]) == (8, 24)
        with np.load(stats, allow_pickle=False) as data:
            cosine, l1 = data["cosine"], data["l1"]
        validate_stats(cosine, l1)

        sample_meta = {k: reference[k] for k in ("task", "states", "episodes", "statistics_sha256",
                                                "state_receipts_sha256", "protocol_sha256")}
        normal = make_schedule(cosine, l1, quotas)
        normal.update(sample_meta)
        assert normal == reference, f"{task}: original BAC replay mismatch"
        banks["native97"]["by_task"][task] = normal
        low = schedule(cosine, l1, updates=1, top_k=protocol["top_k"])
        mask, raw = low["mask"], low["raw_mask"]
        assert raw == mask and not any(mask[0]) and all(all(row) for row in mask[1:]), task
        assert low["updates_added_by_bua"] == 0 and low["selected_blocks"] == normal["selected_blocks"], task
        fresh = ~np.asarray(mask)
        low_entry = dict(sample_meta)
        low_entry.update({k: low[k] for k in ("mask", "raw_mask", "selected_blocks", "selected_names",
                                              "top_k", "updates_added_by_bua")})
        low_entry.update(mask_sha256=digest(mask), raw_mask_sha256=digest(raw),
                         raw_submodule_calls=int((~np.asarray(raw)).sum()), fresh_submodule_calls=int(fresh.sum()),
                         fresh_by_kind={kind: int(fresh[:, i::3].sum()) for i, kind in enumerate(KINDS)},
                         actual_skipped_fraction_all=float(np.mean(mask)),
                         actual_skipped_fraction_optional=float(np.mean(mask[1:])))
        banks["native_min"]["by_task"][task] = low_entry
        for bank in banks.values():
            entry = bank["by_task"][task]
            workload_for_arm("bac75", entry)
            np.testing.assert_array_equal((~np.asarray(entry["raw_mask"])).sum(axis=0),
                                          np.repeat(bank["updates_per_layer"], 3))

    for name, bank in banks.items():
        path = args.output_dir / name / "SCHEDULES.json"
        if args.check or path.exists():
            if read(path) != bank:
                raise ValueError(f"Existing bank differs from recomputed {name}: {path}")
        else:
            write(path, bank)
        totals = [v["fresh_submodule_calls"] for v in bank["by_task"].values()]
        print(f"{name} verified {len(tasks)} tasks, post-BUA {min(totals)}..{max(totals)}, "
              f"mean {np.mean(totals):.2f}, sha256 {sha(path)}  {path}", flush=True)


if __name__ == "__main__":
    main()
