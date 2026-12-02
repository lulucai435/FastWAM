"""Compare freshly reproduced arms with the same frozen Full scene and model input."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ARMS = ("native_min", "native97")


def result(trials):
    return {"completed": len(trials), "successful": sum(trials),
            "SR": sum(trials) / len(trials) if trials else None}


def compare(output_dir):
    with (ROOT / "REFERENCE_SCENES.csv").open(newline="") as stream:
        refs = {(r["task"], int(r["scene"])): r for r in csv.DictReader(stream)}
    assert len(refs) == 500
    outcomes = {}
    report = {}
    for arm in ARMS:
        results = {}
        matches = []
        for path in sorted((output_dir / arm / "runs").glob("*/search/episodes/*.json")):
            r = json.loads(path.read_text())
            key = (r["task"], r["canonical_scene_id"])
            ref = refs[key]
            assert key == (path.parents[2].name, int(path.stem)) and key not in results, path
            assert r["case"]["arm"] == arm and type(r["success"]) is bool, path
            assert (r["scene_seed"], r["pair_sha256"], r["plans"][0]["input_sha256"]) == (
                int(ref["scene_seed"]), ref["pair_sha256"], ref["first_input_sha256"]), path
            results[key] = r["success"]
            if arm == "native97" and ref["historical_native97_success"] != "":
                matches.append(r["success"] == bool(int(ref["historical_native97_success"])))
        report[arm] = result(list(results.values()))
        if arm == "native97":
            report[arm]["matched_historical_scenes"] = len(matches)
            report[arm]["historical_outcomes_reproduced"] = sum(matches)
        outcomes[arm] = results
    common = sorted(outcomes[ARMS[0]].keys() & outcomes[ARMS[1]].keys())
    paired = {arm: result([outcomes[arm][k] for k in common]) for arm in ARMS}
    paired["historical_full"] = result([int(refs[k]["full_success"]) for k in common])
    wins = Counter((outcomes["native_min"][k], outcomes["native97"][k]) for k in common)
    return {"by_arm": report, "on_identical_scenes": paired, "target_per_arm": len(refs),
            "native_min_only_success": wins[True, False], "native97_only_success": wins[False, True]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "local_runs")
    print(json.dumps(compare(parser.parse_args().output_dir), indent=2))
