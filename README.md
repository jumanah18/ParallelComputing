# Parallel Image Processing

ARTI 503 (Parallel Architecture and Programming) group project.

This project speeds up a sequential image-processing program by running it in parallel on multiple CPU cores, then measures how much faster the parallel version is than the sequential baseline.

## What the program does

For every image in the dataset, the pipeline:

1. Reads the image (OpenCV) (using a single core in the sequential code)
2. Converts it to grayscale
3. Applies a Gaussian blur (5x5)
4. Runs Sobel edge detection and saves the edge image
5. Resizes the original image to 128x128
6. Adds a text watermark and saves the result

Each image is independent of the others, so the work can be split between workers without any communication between them.

## Dataset

[Medina 27 Dates Hackathon Dataset v1](https://www.kaggle.com/datasets/firasaalsaidi/medina-27-dates-hackathon-dataset-v1) by firasaalsaidi (Kaggle).

- 1,161 images, 27 date classes
- 480x480 PNG files

## Repository structure

| Path | Purpose |
| --- | --- |
| `src/sequential_process.py` | Sequential version, used as the baseline |
| `src/Parallel_all.py` | Parallel version (`ThreadPoolExecutor`) with four synchronization methods: reduction, critical, atomic and locks |
| `src/race conditions.ipynb` | Unsynchronized parallel version from Assignment 2, kept to show the race conditions |
| `src/stage3_benchmark_CPU2.py` | Stage 3 benchmark: times the sequential and parallel versions for five input sizes and 1, 2, 4 and 8 workers |
| `src/prepare_dataset.py` | Builds the `images_dataset` folder from the Kaggle splits |
| `src/verify_correctness.py` | Compares the parallel output with the sequential output |
| `validation/` | Validation split of the dataset (108 images), enough for a quick test |
| `assignments/` | Reports submitted in the earlier stages |
| `requirements.txt` | Python libraries and their versions |

## How to run

Run every command from the repository root. The code was tested with Python 3.14.6.

1. Install the libraries:

   ```
   git clone https://github.com/jumanah18/ParallelComputing.git
   cd ParallelComputing
   python -m venv .venv
   .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Prepare the dataset. For the full dataset, download it from Kaggle and place its `train`, `validation` and `test` folders in the repository root. For a quick test, skip the download and use the `validation` folder that is already here.

   ```
   python src/prepare_dataset.py
   ```

   It should print `1161 images in 27 class folders` for the full dataset, or `108 images in 27 class folders` for the quick test.

3. Run the sequential version, then the parallel version:

   ```
   python src/sequential_process.py
   python src/Parallel_all.py
   ```

   `Parallel_all.py` runs with 1, 2, 4 and 8 workers. Change `WORKER_COUNTS` to use other values, and `METHOD` to choose `"reduction"`, `"critical"`, `"atomic"` or `"locks"`.

4. Check that the results are correct:

   ```
   python src/verify_correctness.py --repeats 3
   python src/verify_correctness.py --self-test
   ```

   The first command compares every parallel output image with the sequential one, pixel by pixel, and looks for missing images, duplicated work and lost counter updates. The second damages a correct result on purpose to confirm that the script detects errors.

5. To repeat the Stage 3 timing experiments, set `CPU_LABEL` in the benchmark script to the name of the computer and run:

   ```
   python src/stage3_benchmark_CPU2.py
   ```

   It makes 75 timed runs with a 15-second pause before each one, and saves the results in two CSV files in the repository root.

The output images are saved in `sample_output/`.

## References

1. firasaalsaidi, "Medina 27 Dates Hackathon Dataset v1," Kaggle, 2026. https://www.kaggle.com/datasets/firasaalsaidi/medina-27-dates-hackathon-dataset-v1
2. M. F. Sajid, "Image-processing-using-Sequential-Parallel-and-distributed-computing," GitHub, 2025. https://github.com/faizan98515/Image-processing-using-Sequential-Parallel-and-distributed-computing
