import os
import cv2
import time
import threading
import numpy as np
import atomics

from PIL import Image, ImageDraw, ImageFont
from concurrent.futures import ThreadPoolExecutor

# Keep OpenCV from creating additional threads
cv2.setNumThreads(1)

# CONFIGURATION
INPUT_DIR = "images_dataset"
OUTPUT_DIR = "sample_output/output_parallel"
EDGES_DIR = "sample_output/output_parallel_edges"

print("Dataset exists:", os.path.isdir(INPUT_DIR))

if os.path.isdir(INPUT_DIR):
    print("Dataset folders:", len(os.listdir(INPUT_DIR)))
else:
    print("ERROR: Check the dataset folder path.")


WATERMARK_TEXT = "ARTI 503 Parallel Project"
RESIZE_SHAPE = (128, 128)
FONT_PATH = None
BLUR_KERNEL = (5, 5)

# Number of workers
WORKER_COUNTS = [1, 2, 4, 8]

# Can be Changed to "atomic", "reduction", "locks"
METHOD = "reduction"

# Shared variables
processed_counter = 0
error_records = []

# Atomic counter
atomic_counter = atomics.atomic(
    width=4,
    atype=atomics.INT
)

# Protect shared error records
error_lock = threading.Lock()

# Critical section lock
critical_lock = threading.Lock()

# Locks synchronization 
counter_lock = threading.Lock()
records_lock = threading.Lock()

# IMAGE PROCESSING FUNCTIONS


def add_watermark(image_pil, text, font_path=None):

    draw = ImageDraw.Draw(image_pil)

    if font_path and os.path.exists(font_path):
        font = ImageFont.truetype(font_path, 14)
    else:
        font = ImageFont.load_default()

    left, top, right, bottom = draw.textbbox(
        (0, 0), text, font=font
    )

    text_w = right - left
    text_h = bottom - top

    x = image_pil.width - text_w - 8
    y = image_pil.height - text_h - 8

    draw.text((x, y), text, fill=(255, 255, 255), font=font)

    return image_pil


def detect_edges(img_bgr):

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(
        gray, BLUR_KERNEL, 0
    )

    grad_x = cv2.Sobel(
        blurred, cv2.CV_64F, 1, 0, ksize=3
    )

    grad_y = cv2.Sobel(
        blurred, cv2.CV_64F, 0, 1, ksize=3
    )

    magnitude = cv2.magnitude(grad_x, grad_y)

    return cv2.convertScaleAbs(magnitude)


# PROCESS ONE IMAGE

def process_image(task):

    global processed_counter, error_records

    img_path, output_path, edges_path = task

    try:

        img = cv2.imread(img_path)

        if img is None:
            raise ValueError("Invalid image")

        # Sobel edge detection
        edges = detect_edges(img)

        if not cv2.imwrite(edges_path, edges):
          raise ValueError("Failed to save edge image")

        # Resize
        img_resized = cv2.resize(img, RESIZE_SHAPE)

        # Add watermark
        img_pil = Image.fromarray(
            cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        )

        img_pil = add_watermark(
            img_pil, WATERMARK_TEXT, FONT_PATH
        )

        final_img = cv2.cvtColor(
            np.array(img_pil),
            cv2.COLOR_RGB2BGR
        )

        if not cv2.imwrite(output_path, final_img):
          raise ValueError("Failed to save processed image")

        # ---- SHARED UPDATES (success) ----

        if METHOD == "critical":

            with critical_lock:
                processed_counter += 1
                error_records.append({
                    "image": img_path,
                    "status": "success"
                })
                # print("Processed:", img_path)

       
        elif METHOD == "atomic":

            # Atomic counter update
            atomic_counter.fetch_add(1)

            # Safely record processed image
            with error_lock:
                error_records.append({
                    "image": img_path,
                    "status": "success"
                })

        elif METHOD == "reduction":
            return (1, {
                "image": img_path,
                "status": "success"
            })
        
       
        elif METHOD == "locks":

            # Lock 1: Protect shared counter
            with counter_lock:
                processed_counter += 1

            # Lock 2: Protect shared error records
            with records_lock:
                error_records.append({
                    "image": img_path,
                    "status": "success"
                })

        return 1

    except Exception as e:

        if METHOD == "critical":

            with critical_lock:

                error_records.append({

                    "image": img_path,

                    "status": str(e)

                })

        elif METHOD == "atomic":

            with error_lock:

                error_records.append({

                    "image": img_path,

                    "status": str(e)

                })

        elif METHOD == "reduction":
             print("Error:", img_path, e)
             return (0, {
                    "image": img_path,
                    "status": str(e)
                })

        # elif METHOD == "locks":
        elif METHOD == "locks":

            # Protect shared error records
            with records_lock:

                error_records.append({

                    "image": img_path,

                    "status": str(e)

                })

        print("Error:", img_path, e)

        return 0


# PARALLEL PROCESSING

def parallel_preprocess():

    global processed_counter, error_records

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(EDGES_DIR, exist_ok=True)

    tasks = []

    # Prepare image tasks
    for class_name in os.listdir(INPUT_DIR):

        class_path = os.path.join(INPUT_DIR, class_name)

        if not os.path.isdir(class_path):
            continue

        output_class = os.path.join(
            OUTPUT_DIR, class_name
        )

        edges_class = os.path.join(
            EDGES_DIR, class_name
        )

        os.makedirs(output_class, exist_ok=True)
        os.makedirs(edges_class, exist_ok=True)

        for img_name in os.listdir(class_path):

            img_path = os.path.join(
                class_path, img_name
            )

            output_path = os.path.join(
                output_class, img_name
            )

            edges_path = os.path.join(
                edges_class, img_name
            )

            tasks.append(
                (img_path, output_path, edges_path)
            )

    for workers in WORKER_COUNTS:

        # Reset counter and records
        processed_counter = 0
        error_records = []

        if METHOD == "atomic":
            atomic_counter.store(0)

        start_time = time.time()

        # Execute tasks in parallel
        with ThreadPoolExecutor(
            max_workers=workers
        ) as executor:

            results = list(
                executor.map(process_image, tasks)
            )

            if METHOD == "atomic":
                total_processed = sum(results)
                processed_counter = atomic_counter.load()

            elif METHOD == "reduction":
                total_processed = sum(
                    result[0] for result in results
                )

                error_records = [
                    result[1] for result in results
                ]

                processed_counter = total_processed

            else:
                total_processed = sum(results)
   

        end_time = time.time()

    

        print("\n========== RESULTS ==========")

        print("Method:", METHOD)

        print("Workers:", workers)

        print("Total images:", len(tasks))

        print("Successfully processed:", total_processed)

        print("Shared counter", processed_counter)

        print("Shared records:", len(error_records))

        print("Parallel Processing Time:",
              round(end_time - start_time, 2), "seconds")

        print("=============================")


if __name__ == "__main__":

    print("OpenCV threads:", cv2.getNumThreads())

    parallel_preprocess()
