"""
ARTI 503 - Stage 3 benchmark (Group 2)

Runs the SEQUENTIAL version and the PARALLEL version (ThreadPoolExecutor + Reduction)
of the image-processing pipeline on several input sizes and worker counts.

For every input size:
  - sequential version: RUNS timed runs
  - parallel version:   RUNS timed runs for each worker count
A warm-up run is done first and is not recorded.

At the end it prints a results table (time, standard deviation, speed-up, efficiency,
correctness) and saves two CSV files for the report:
  results_<CPU_LABEL>_summary.csv  (one row per configuration)
  results_<CPU_LABEL>_runs.csv     (every single run)

Member 3 and Member 4 should run this SAME file, changing only CPU_LABEL.
"""
import os
import cv2
import csv
import time
import platform
import statistics
import numpy as np
from PIL import Image, ImageDraw, ImageFont, __version__ as PIL_VERSION
from concurrent.futures import ThreadPoolExecutor

# Keep OpenCV from creating its own threads, so all parallelism comes from our workers
cv2.setNumThreads(1)

# ------------------------------------------------------------------ CONFIGURATION
CPU_LABEL = "CPU2"                         # Member 3: "CPU1"   Member 4: "CPU2"
INPUT_DIR = "images_dataset"               # folder with the 27 class folders
OUTPUT_DIR = "sample_output/stage3"        # outputs are written here (overwritten each run)

INPUT_SIZES = [100, 250, 500, 750, 1161]   # same sizes as Stage 1
WORKER_COUNTS = [1, 2, 4, 8]
RUNS = 3                                   # timed runs per configuration
COOLDOWN_SECONDS = 15                      # pause between runs (not timed) so the laptop does not overheat

WATERMARK_TEXT = "ARTI 503 Parallel Project"
RESIZE_SHAPE = (128, 128)
BLUR_KERNEL = (5, 5)
FONT = ImageFont.load_default()


# ------------------------------------------------------------------ IMAGE PROCESSING (same as before)
def add_watermark(image_pil, text):
    draw = ImageDraw.Draw(image_pil)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=FONT)
    x = image_pil.width - (right - left) - 8
    y = image_pil.height - (bottom - top) - 8
    draw.text((x, y), text, fill=(255, 255, 255), font=FONT)
    return image_pil


def detect_edges(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, BLUR_KERNEL, 0)
    grad_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    return cv2.convertScaleAbs(cv2.magnitude(grad_x, grad_y))


def process_image(task):
    """Process ONE image. Returns (1, record) on success or (0, record) on failure.
    No shared variable is changed here (reduction approach)."""
    img_path, output_path, edges_path = task
    try:
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError("Invalid image")
        if not cv2.imwrite(edges_path, detect_edges(img)):
            raise ValueError("Failed to save edge image")
        img_resized = cv2.resize(img, RESIZE_SHAPE)
        img_pil = Image.fromarray(cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB))
        img_pil = add_watermark(img_pil, WATERMARK_TEXT)
        final_img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(output_path, final_img):
            raise ValueError("Failed to save processed image")
        return (1, {"image": img_path, "status": "success"})
    except Exception as e:
        return (0, {"image": img_path, "status": str(e)})


# ------------------------------------------------------------------ TASK LISTS
def list_all_images():
    """All image paths, sorted so every computer uses exactly the same order."""
    paths = []
    for class_name in sorted(os.listdir(INPUT_DIR)):
        class_path = os.path.join(INPUT_DIR, class_name)
        if os.path.isdir(class_path):
            for img_name in sorted(os.listdir(class_path)):
                paths.append((class_name, img_name))
    return paths


def pick_subset(all_images, n):
    """Pick n images spread evenly over the whole (sorted) dataset, so every size
    includes images from all classes. The same n always gives the same images."""
    total = len(all_images)
    if n >= total:
        return list(all_images)
    return [all_images[(i * total) // n] for i in range(n)]


def build_tasks(images, version):
    tasks = []
    for class_name, img_name in images:
        out_dir = os.path.join(OUTPUT_DIR, version, "watermarked", class_name)
        edge_dir = os.path.join(OUTPUT_DIR, version, "edges", class_name)
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(edge_dir, exist_ok=True)
        tasks.append((os.path.join(INPUT_DIR, class_name, img_name),
                      os.path.join(out_dir, img_name),
                      os.path.join(edge_dir, img_name)))
    return tasks


# ------------------------------------------------------------------ SEQUENTIAL AND PARALLEL VERSIONS
def run_sequential(tasks):
    start = time.perf_counter()
    results = [process_image(t) for t in tasks]       # one image after another
    elapsed = time.perf_counter() - start
    return elapsed, results


def run_parallel(tasks, workers):
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(process_image, tasks))   # images shared among workers
    elapsed = time.perf_counter() - start
    return elapsed, results


def check_correct(results, tasks):
    """Correct = every image processed successfully, once, with none missing or duplicated."""
    processed = sum(r[0] for r in results)            # reduction: combine results at the end
    recorded = [r[1]["image"] for r in results]
    expected = {t[0] for t in tasks}
    ok = (processed == len(tasks) and len(recorded) == len(tasks)
          and set(recorded) == expected and len(set(recorded)) == len(recorded))
    return ok, processed


# ------------------------------------------------------------------ SYSTEM INFORMATION
def print_system_info():
    print("=" * 62)
    print(f" STAGE 3 BENCHMARK - {CPU_LABEL}")
    print("=" * 62)
    print("Computer name :", platform.node())
    print("OS            :", platform.platform())
    print("Processor     :", platform.processor() or "(see Task Manager)")
    print("Logical CPUs  :", os.cpu_count())
    try:
        import psutil
        print("Physical cores:", psutil.cpu_count(logical=False))
        print("RAM (GB)      :", round(psutil.virtual_memory().total / 1024**3, 1))
    except ImportError:
        print("Physical cores / RAM: check Task Manager (psutil not installed)")
    print("Python        :", platform.python_version())
    print("OpenCV        :", cv2.__version__, "| OpenCV threads:", cv2.getNumThreads())
    print("NumPy         :", np.__version__)
    print("Pillow        :", PIL_VERSION)
    print("Input sizes   :", INPUT_SIZES)
    print("Worker counts :", WORKER_COUNTS)
    print("Timed runs    :", RUNS, "per configuration (+1 warm-up)")
    print("=" * 62)


# ------------------------------------------------------------------ MAIN
def main():
    print_system_info()
    all_images = list_all_images()
    print(f"Images found in dataset: {len(all_images)}")
    if not all_images:
        print("ERROR: no images found. Check INPUT_DIR.")
        return

    sizes = [n for n in INPUT_SIZES if n <= len(all_images)]
    summary, raw = [], []

    # Warm-up (not recorded): reads every image once so later runs are not slowed by the first disk read
    print("\nWarm-up run on the full dataset (not recorded)...")
    run_parallel(build_tasks(pick_subset(all_images, max(sizes)), "parallel"), max(WORKER_COUNTS))

    for n in sizes:
        images = pick_subset(all_images, n)
        seq_tasks = build_tasks(images, "sequential")
        par_tasks = build_tasks(images, "parallel")
        print(f"\n---------------- Input size: {n} images ----------------")

        configs = [("Sequential", 0)] + [("Parallel", w) for w in WORKER_COUNTS]
        seq_mean = None
        for version, workers in configs:
            times, all_ok = [], True
            for r in range(1, RUNS + 1):
                time.sleep(COOLDOWN_SECONDS)
                if version == "Sequential":
                    t, results = run_sequential(seq_tasks)
                    ok, processed = check_correct(results, seq_tasks)
                else:
                    t, results = run_parallel(par_tasks, workers)
                    ok, processed = check_correct(results, par_tasks)
                times.append(t)
                all_ok = all_ok and ok
                label = "Sequential" if version == "Sequential" else f"Parallel, {workers} workers"
                print(f"  {label:<22} run {r}: {t:7.2f} s   processed {processed}/{n}  {'OK' if ok else 'WRONG'}")
                raw.append([CPU_LABEL, n, version, workers or 1, r, round(t, 4), processed, "Yes" if ok else "No"])

            mean = statistics.mean(times)
            std = statistics.stdev(times) if len(times) > 1 else 0.0
            if version == "Sequential":
                seq_mean = mean
                speedup, eff, w = 1.0, 100.0, 1
            else:
                speedup = seq_mean / mean
                eff = speedup / workers * 100
                w = workers
            summary.append([CPU_LABEL, n, version, w, round(mean, 2), round(std, 2),
                            round(speedup, 2), round(eff, 1), "Yes" if all_ok else "No"])

    # ---- Print summary table
    print("\n" + "=" * 78)
    print(f" RESULTS - {CPU_LABEL}   (average of {RUNS} runs; speed-up = sequential time / parallel time)")
    print("=" * 78)
    print(f"{'Images':>7} {'Version':<11} {'Workers':>7} {'Avg (s)':>9} {'Std (s)':>8} "
          f"{'Speed-up':>9} {'Efficiency':>11} {'Correct':>8}")
    for row in summary:
        _, n, version, w, mean, std, sp, eff, ok = row
        print(f"{n:>7} {version:<11} {w:>7} {mean:>9.2f} {std:>8.2f} {sp:>9.2f} {eff:>10.1f}% {ok:>8}")
    print("=" * 78)

    # ---- Save CSV files
    with open(f"results_{CPU_LABEL}_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["CPU", "Images", "Version", "Workers", "Avg time (s)", "Std (s)",
                    "Speed-up", "Efficiency (%)", "Correct"])
        w.writerows(summary)
    with open(f"results_{CPU_LABEL}_runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["CPU", "Images", "Version", "Workers", "Run", "Time (s)", "Processed", "Correct"])
        w.writerows(raw)
    print(f"Saved results_{CPU_LABEL}_summary.csv and results_{CPU_LABEL}_runs.csv")


if __name__ == "__main__":
    main()
