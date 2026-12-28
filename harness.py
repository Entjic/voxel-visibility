"""Runs algorithms on the benchmark cases, times them and scores them against the reference."""
import argparse
import importlib
import json
import time
from pathlib import Path

import numpy as np

import report
import scenes
import scoring

NAMES = ["frontier", "lines", "beams", "sweep", "resolve"]
WARM_UP = "hull-4k/salvo"


def load_algo(name):
    return importlib.import_module(f"algos.{name}").Algo


def billed(call, *args):
    start = time.process_time()
    result = call(*args)
    return result, (time.process_time() - start) * 1e3


def execute(Algo, scene, seed=0):
    """masks[i] is the shown set after salvo i (0 = initial); born[c] is the tick in which c was last reported."""
    algo, prepare = billed(lambda: Algo(scene.dims, scene.shapes, scene.shape_id.copy(), seed=seed))
    seen, init = billed(algo.init)
    shown, born = seen.copy(), np.where(seen, 0, -1).astype(np.int32)
    masks, borns = [shown.copy()], [born.copy()]
    steps, flushes, clock = [], [], 0

    def record(found):
        found = np.unique(found[~shown[found]])
        shown[found], born[found] = True, clock
        return len(found)

    prompt = late = 0
    for salvo in scene.salvos:
        for cells, new_shapes in salvo:
            clock += 1
            found, ms = billed(algo.step, cells.copy(), new_shapes.copy())
            shown[cells], born[cells] = False, -1
            prompt += record(found)
            steps.append(ms)
        if hasattr(algo, "flush"):
            found, ms = billed(algo.flush)
            late += record(found)
            flushes.append(ms)
        masks.append(shown.copy())
        borns.append(born.copy())
    timing = dict(prepare_ms=prepare, init_ms=init, update_ms=sum(steps) + sum(flushes), worst_step_ms=max(steps, default=0),
                  worst_flush_ms=max(flushes, default=0), memory_mb=algo.memory() / 2**20)
    return timing, dict(prompt=prompt, late=late), masks, borns, getattr(algo, "witness", None)


def tally(rows):
    """Sums the states of one run. Keys of missed and required are the exposure buckets."""
    total = lambda key: {bucket: sum(row[key][bucket] for row in rows) for bucket, _, _ in scoring.BUCKETS}
    return dict(missed=total("missed_by_mu"), required=total("required_by_mu"),
                **{key: sum(row[key] for row in rows) for key in ("lasting", "lasting_missed", "brief", "brief_missed")},
                unresolved=sum(row["unresolved"] + row["early"] for row in rows),
                leaks=sum(row["proven_invisible"] for row in rows))


def add(a, b):
    return {k: add(a[k], b[k]) if isinstance(a[k], dict) else a[k] + b[k] for k in a}


def run(name, algos, seeds, scored=True, instance=0):
    scene = scenes.load(name, instance)
    truth = scoring.Truth(scene) if scored else None
    out = dict(dims=scene.dims, shapes=len(scene.shapes), changes=scene.changes, algos={})
    for algo in algos:
        timings, total = [], None
        for seed in range(seeds):
            try:
                timing, found, masks, borns, witness = execute(load_algo(algo), scene, seed)
            except Exception as error:
                print(f"{algo} failed on {name}: {error!r}")
                break
            timings.append(timing)
            if truth:
                found |= tally(scoring.score(scene, masks, borns, truth=truth, witness=witness))
            total = add(total, found) if total else found
        else:
            out["algos"][algo] = {k: float(np.median([t[k] for t in timings])) for k in timings[0]} | total
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("algo", nargs="*", help=f"default: {' '.join(NAMES)}")
    parser.add_argument("--suite", choices=["full", *scenes.SUITES], default="quick")
    parser.add_argument("--case", default="*", help="pattern, for example 'rodan/*' or '*/doors'")
    parser.add_argument("--seeds", type=int, default=3, help="runs per case; times are medians, misses are summed")
    parser.add_argument("--instance", type=int, default=0, help="another number draws every case anew")
    parser.add_argument("--no-score", action="store_true", help="only measure time")
    parser.add_argument("--out", type=Path, help="JSON file; results it already holds are kept")
    parser.add_argument("--report", type=Path, help="write the tables as Markdown")
    args = parser.parse_args()
    results = json.loads(args.out.read_text()) if args.out and args.out.exists() else {}
    algos = args.algo or NAMES
    for algo in algos:
        execute(load_algo(algo), scenes.load(WARM_UP))
    for name in scenes.names(args.suite, args.case):
        todo = [algo for algo in algos if algo not in results.get(name, {"algos": {}})["algos"]]
        if todo:
            new = run(name, todo, args.seeds, not args.no_score, args.instance)
            new["algos"] = results.get(name, new)["algos"] | new["algos"]
            results[name] = new
            if args.out:
                args.out.write_text(json.dumps(results, indent=1))
        report.show(name, results[name])
    if args.report:
        args.report.write_text(report.markdown(results))


if __name__ == "__main__":
    main()
