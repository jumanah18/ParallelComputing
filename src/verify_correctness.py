"""Check that the parallel program gives the same result as the sequential program.

The script runs sequential_process.py once to create the reference images, then runs
Parallel_all.py with every synchronization method and worker count. After each run it
checks four things:

    1. Count      - success count, shared counter and records all equal the number of images
    2. Missing    - every input image has one processed image and one edge image
    3. Duplicated - no image was processed more than once
    4. Pixels     - every output image is identical to the sequential one

The output folders are emptied before each run, so images left by an earlier run
cannot hide a missing one.

Run from the repository root:
    python src/verify_correctness.py
    python src/verify_correctness.py --repeats 3
    python src/verify_correctness.py --self-test    # check that errors are detected
"""
import argparse
import contextlib
import csv
import io
import os
import shutil
import sys
from collections import Counter

import cv2
import numpy as np

import sequential_process as seq
import Parallel_all as par

METHODS = ["reduction", "critical", "atomic", "locks"]
WORKERS = [1, 2, 4, 8]
RESULTS_FILE = "sample_output/correctness_results.csv"


def list_images(folder):
    """Return the set of class/image names inside a folder."""
    return {f"{class_name}/{img_name}"
            for class_name in os.listdir(folder)
            if os.path.isdir(os.path.join(folder, class_name))
            for img_name in os.listdir(os.path.join(folder, class_name))}


def empty_folders(*folders):
    for folder in folders:
        shutil.rmtree(folder, ignore_errors=True)


def count_different(reference_dir, output_dir, names):
    """Count the images whose size or pixel values differ from the reference."""
    different = 0
    for name in names:
        a = cv2.imread(os.path.join(reference_dir, name), cv2.IMREAD_UNCHANGED)
        b = cv2.imread(os.path.join(output_dir, name), cv2.IMREAD_UNCHANGED)
        if a is None or b is None or not np.array_equal(a, b):
            different += 1
    return different


def check_outputs(expected, records, counter):
    """Compare the last parallel run with the input list and the sequential output."""
    processed = list_images(par.OUTPUT_DIR)
    edges = list_images(par.EDGES_DIR)

    times_processed = Counter(record["image"] for record in records)
    successes = sum(record["status"] == "success" for record in records)

    result = {
        "images": len(expected),
        "success": successes,
        "counter": counter,
        "records": len(records),
        "missing": len(expected - processed) + len(expected - edges),
        "unexpected": len(processed - expected) + len(edges - expected),
        "duplicated": sum(n - 1 for n in times_processed.values()),
        "different_processed": count_different(seq.OUTPUT_DIR, par.OUTPUT_DIR, expected & processed),
        "different_edges": count_different(seq.EDGES_DIR, par.EDGES_DIR, expected & edges),
    }
    result["correct"] = (
        successes == counter == len(records) == len(times_processed) == len(expected)
        and result["missing"] == result["unexpected"] == result["duplicated"] == 0
        and result["different_processed"] == result["different_edges"] == 0
    )
    return result


def run_parallel(method, workers):
    """Run Parallel_all.py once with one method and one worker count."""
    empty_folders(par.OUTPUT_DIR, par.EDGES_DIR)
    par.METHOD = method
    par.WORKER_COUNTS = [workers]
    with contextlib.redirect_stdout(io.StringIO()):
        par.parallel_preprocess()


def self_test(expected):
    """Damage a correct result on purpose and confirm that each error is found."""
    names = sorted(expected)
    run_parallel("reduction", 4)

    os.remove(os.path.join(par.OUTPUT_DIR, names[0]))                  # missing image

    changed_path = os.path.join(par.EDGES_DIR, names[1])               # one changed pixel
    image = cv2.imread(changed_path, cv2.IMREAD_UNCHANGED)
    image[0, 0] = 255 - image[0, 0]
    cv2.imwrite(changed_path, image)

    records = par.error_records + [par.error_records[2]]               # duplicated work
    r = check_outputs(expected, records, par.processed_counter - 1)    # lost counter update

    found = {
        "missing image": r["missing"] == 1,
        "changed pixel": r["different_edges"] == 1,
        "duplicated image": r["duplicated"] == 1,
        "lost counter update": r["counter"] == r["images"] - 1,
        "run marked as not correct": not r["correct"],
    }
    for name, ok in found.items():
        print(f"{name:28s}", "detected" if ok else "NOT DETECTED")
    return all(found.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=1, help="runs per configuration")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    expected = list_images(seq.INPUT_DIR)
    print("Input images:", len(expected))

    empty_folders(seq.OUTPUT_DIR, seq.EDGES_DIR)
    seq.sequential_preprocess()
    if list_images(seq.OUTPUT_DIR) != expected or list_images(seq.EDGES_DIR) != expected:
        print("The sequential output is not complete, so it cannot be used as the reference.")
        return False

    if args.self_test:
        return self_test(expected)

    rows = []
    for method in METHODS:
        for workers in WORKERS:
            for run in range(1, args.repeats + 1):
                run_parallel(method, workers)
                row = {"method": method, "workers": workers, "run": run}
                row.update(check_outputs(expected, par.error_records, par.processed_counter))
                rows.append(row)
                print(f"{method:10s} workers={workers} run={run} "
                      f"counter={row['counter']} records={row['records']} "
                      f"missing={row['missing']} duplicated={row['duplicated']} "
                      f"different={row['different_processed'] + row['different_edges']} "
                      f"{'CORRECT' if row['correct'] else 'NOT CORRECT'}")

    with open(RESULTS_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    correct = sum(row["correct"] for row in rows)
    print(f"\nCorrect runs: {correct} of {len(rows)} (saved to {RESULTS_FILE})")
    return correct == len(rows)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
