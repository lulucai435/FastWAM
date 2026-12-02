"""Prepare, run and resume one literal BAC arm on canonical RoboTwin scenes."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from uuid import uuid4

HERE = Path(__file__).resolve().parent
AUDITS = HERE.parent
REPO = AUDITS.parent
PILOT = AUDITS / "bac_transfer_verification_20261129_v1/closed_loop"
REFERENCE = AUDITS / "bac_terminal50x10_20261129_v1"
SOURCE = AUDITS / "acs50_10scenes_20261126_v1"
EXP = AUDITS / "full_bac50_sr_20261125_v1"
BASE = AUDITS / "action_residual_acs_20261019_v1"
COHORT = AUDITS / "acs50_joint_20261129_v1/COHORT.json"
COHORT_SHA = "47ff202c8b8ff242df1f11802002ee507eb65a498ade8dd423f0aa55d0c56b18"
BANK_SHA = {"native_min": "707158abe16fd4bb13dc60aeccfa06dce08b03a8bc1571d3e677482b5b21e03e",
            "native97": "24978396a98e0c58ef24a8d173d87c7439bfc4210897b204cf0da5f472ecee0d"}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def freeze(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing evaluation snapshot differs at {path}. Use a fresh output directory.")
        return
    tmp = path.with_name("." + path.name + "." + uuid4().hex)
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def freeze_json(path, data):
    freeze(path, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def adapted(source, edits=()):
    text = source.read_text()
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError(f"Unexpected historical source at {source}: {old!r}")
        text = text.replace(old, new)
    return text.encode()


def prepare(out, variant, bank_path):
    sys.path.insert(1, str(EXP))
    from bac_workload import workload_for_arm
    if sha(COHORT) != COHORT_SHA or sha(bank_path) != BANK_SHA[variant]:
        raise ValueError("Canonical cohort or generated native bank checksum mismatch")
    cohort = read(COHORT)
    bank = read(bank_path)
    assert bank["variant"] == variant and bank["force_terminal"] is False
    spec = read(REFERENCE / "PROTOCOL.json")
    tasks = spec["tasks"]
    assert len(tasks) == 50 and set(tasks) == set(cohort["tasks"]) == set(bank["by_task"])
    canonical = read(REFERENCE / "CASES.json")["tasks"]
    cases, schedules = {}, {}
    for task in tasks:
        rows = cohort["tasks"][task]
        assert len(rows) == len(canonical[task]) == spec["scenes_per_task"] == 10
        cases[task] = []
        for scene, row in enumerate(rows):
            pairfile = SOURCE / "pairs" / task / f"{scene:04d}.json"
            assert row["scene"] == canonical[task][scene]["scene_id"] == canonical[task][scene]["case_id"] == scene
            assert sha(pairfile) == row["pair_sha256"] and read(pairfile)["scene_seed"] == row["seed"]
            cases[task].append(dict(canonical[task][scene], arm=variant))
        entry = bank["by_task"][task]
        w = workload_for_arm("bac75", entry)
        schedules[task] = {variant: {"mask": entry["mask"], "workload": w}}
    # Keep the native evaluator and graph gate. Only bind paths, allowed arm and receipt metadata.
    audit_path = f"Path({str(AUDITS)!r})"
    code = {
        "common.py": adapted(PILOT/"common.py", [("ROOT.parents[1]", audit_path),
                ("from intervention import ARMS", f"ARMS = ({variant!r},)")]),
        "budget_router.py": adapted(PILOT/"budget_router.py", [("ROOT.parents[1]", audit_path)]),
        "sr_adapter.py": adapted(REFERENCE/"sr_adapter.py", [
                ("same compiled BACLoop; post-BUA timing intervention", "compiled BACLoop with literal ten-step post-BUA schedule")]),
        "cohort.py": adapted(PILOT/"cohort.py", [("AUDIT = ROOT.parent", f"AUDIT = {audit_path}")]),
        "native_recovery.py": adapted(PILOT/"native_recovery.py"),
        "eval_paired.py": adapted(REFERENCE/"eval_paired.py"),
        "runner.py": adapted(REFERENCE/"runner.py", [
                ("assets=read(BASE/'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin']", "assets=protocol()['runtime_assets']")]),
        "runtime_env.sh": adapted(HERE/"local_runtime.sh"),
    }
    assets = read(BASE/"BASE_EXECUTION_MANIFEST.json")["assets"]["robotwin"]
    files = {key: REPO/"data/robotwin_h64_assets/release"/Path(assets[key]).name for key in ("checkpoint", "stats")}
    for path in [*files.values(), REPO/".venv/bin/python", SOURCE/"robotwin_root/script/eval_policy.py",
                 SOURCE/"robotwin_root/policy/fastwam_policy/deploy_policy.py",
                 AUDITS/"next_wam_20261022_v1/fastwam_source/configs/sim_robotwin.yaml"]:
        if not path.is_file():
            raise FileNotFoundError(f"Required local environment file missing: {path}")
    assert sha(files["stats"]) == assets["stats_sha"]
    spec.update(arms=[variant], bac_backend="literal ten-step BAC port with per-task post-BUA branch schedules",
                scene_source=str(SOURCE/"pairs"), schedule_bank_sha256=sha(bank_path),
                runtime_assets={key:str(path) for key,path in files.items()}, checkpoint_sha256=assets["checkpoint_sha"])
    for name, content in code.items():
        freeze(out/name, content)
    freeze_json(out/"PROTOCOL.json", spec)
    freeze_json(out/"CASES.json", {"tasks": cases})
    freeze_json(out/"SCHEDULES.json", {"source_bank_sha256": sha(bank_path), "by_task": schedules})
    pinned = {out/name for name in (*code, "PROTOCOL.json", "CASES.json", "SCHEDULES.json")}
    pinned.update((HERE/"run_local.py", bank_path, COHORT, EXP/"bac_workload.py",
                   AUDITS/"full_bac_20261021_v1/bac_runtime.py", BASE/"runtime.py", BASE/"model_io.py",
                   AUDITS/"video_refresh_20261021_v1/video_policy.py", SOURCE/"robotwin_root/script/eval_policy.py",
                   SOURCE/"robotwin_root/policy/fastwam_policy/deploy_policy.py", files["stats"]))
    freeze_json(out/"MANIFEST.json", {"variant":variant, "source":"fresh native rollout",
                                       "files":{str(p):sha(p) for p in sorted(pinned)}})
    return tasks, files["checkpoint"], assets["checkpoint_sha"]


def summary(common, tasks, variant):
    successes = plans = elapsed = n = 0
    by_task = {}
    for task in tasks:
        found = wins = 0
        for scene in range(10):
            record = common.load_episode(task, scene, artifacts=False)
            if record is not None:
                found += 1
                wins += int(record["success"])
                plans += record["replans"]
                elapsed += record["total_selection_and_model_ms"]
        by_task[task] = {"completed": found, "successful": wins}
        n += found
        successes += wins
    value = {"variant":variant, "target":500, "completed":n, "successful":successes,
             "SR":successes/n if n else None, "selector_model_ms_per_plan":elapsed/plans if plans else None,
             "total_plans":plans, "by_task":by_task}
    common.write(common.ROOT/"RESULTS.json", value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=BANK_SHA)
    parser.add_argument("--task", nargs="+", action="extend", help="canonical task name(s); default all 50")
    parser.add_argument("--scene", type=int, choices=range(10), nargs="+", action="extend", help="scene index(es); default 0..9")
    parser.add_argument("--output-dir", type=Path, default=HERE/"local_runs", help="parent for isolated <variant>/ output")
    parser.add_argument("--bank-dir", type=Path, default=HERE/"banks", help="parent of native_min/ and native97/ banks")
    parser.add_argument("--preflight", action="store_true", help="prepare and inspect selected pairs/receipts on CPU")
    args = parser.parse_args()
    if not __debug__:
        parser.error("launch without -O to enable rollout and workload validation")
    out = (args.output_dir/args.variant).resolve()
    bank_dir = args.bank_dir.resolve()
    bank_path = bank_dir/args.variant/"SCHEDULES.json"
    if out == bank_dir or out.is_relative_to(bank_dir) or not bank_path.is_file():
        parser.error(f"Use a separate output directory and an existing generated bank at {bank_path}")
    if out.exists() and any(out.iterdir()) and not (out/"native_local.lock").is_file():
        parser.error(f"Output is already in use by another experiment: {out}")
    out.mkdir(exist_ok=True, parents=True)
    with (out/"native_local.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tasks, ckpt, digest = prepare(out, args.variant, bank_path)
        selected = list(dict.fromkeys(args.task or tasks))
        if set(selected) - set(tasks):
            parser.error(f"Unknown task(s): {set(selected)-set(tasks)}")
        scenes = list(dict.fromkeys(args.scene or range(10)))
        sys.path.insert(0, str(out))
        import common
        from runner import run_arm
        assert common.ROOT == out and common.ARMS == (args.variant,)
        common.verify()
        pending = {task:[i for i in scenes if common.load_episode(task, i) is None] for task in selected}
        n_pending = sum(map(len, pending.values()))
        print(f"{args.variant} | {len(selected)*len(scenes)} selected, {n_pending} pending | {out}", flush=True)
        summary(common, tasks, args.variant)
        if args.preflight or n_pending == 0:
            return
        assert sha(ckpt) == digest, "FastWAM release checkpoint checksum mismatch"
        os.environ.update(BAC_LOCAL_REPO=str(REPO), BAC_LOCAL_OUT=str(out), PYTHONDONTWRITEBYTECODE="1")
        os.environ.pop("ACS_ADMISSION_ONLY", None)
        subprocess.run(["bash", str(out/"runtime_env.sh"), "-c",
                        "import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1; print(torch.cuda.get_device_name(0), flush=True)"],
                       check=True)
        attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
        try:
            for task in selected:
                if pending[task]:
                    if not run_arm(task, pending[task], attempt, args.variant):
                        raise RuntimeError(f"Selected canonical scenes unavailable or locked for {task}")
                    summary(common, tasks, args.variant)
        finally:
            summary(common, tasks, args.variant)


if __name__ == "__main__":
    main()
