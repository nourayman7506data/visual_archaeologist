# Visual Archaeologist

## 1. Project Overview

**Visual Archaeologist** is a Computer Vision project that reconstructs an image after it has been divided into 16 shuffled fragments. The image is arranged as a **4 × 4 grid**. The system analyzes the visual information along the fragment edges, compares possible neighboring fragments, and searches for a high-scoring arrangement to rebuild the image.

The project includes a graphical user interface (GUI) where the user selects the 16 fragment images and starts the reconstruction process.

## 2. Main Features

- Reconstructs an image from exactly 16 shuffled fragments.
- Uses image preprocessing and visual feature extraction.
- Compares fragment boundaries to estimate which pieces belong next to each other.
- Uses ORB features and edge information during matching.
- Uses Beam Search followed by pairwise swap refinement to find a suitable 4 × 4 arrangement.
- Displays the uploaded fragments and the reconstructed result in the GUI.
- Saves the reconstructed image as `reconstructed_image.png`.
- Keeps the original fragment dimensions; all 16 fragments must have identical dimensions.

## 3. Project Files and Code Explanation

| File | Responsibility |
|---|---|
| `gui.py` | Creates the desktop GUI. It lets the user select 16 image fragments, previews the input, runs reconstruction, displays the result, and saves the output image. |
| `reconstruction.py` | Contains the main reconstruction pipeline. It validates the fragments, calculates matching matrices, finds the best arrangement, assembles the image, and includes optional evaluation and dataset-sample functions. |
| `image_loader.py` | Finds supported image files and loads or saves images using OpenCV without resizing them. |
| `preprocessing.py` | Prepares fragments for analysis, including grayscale conversion, blurring, and edge detection. |
| `feature_extraction.py` | Extracts ORB keypoints and descriptors, edge density, horizontal and vertical distributions, and information from the four fragment sides. |
| `fragment_matching.py` | Compares fragment features and builds horizontal and vertical compatibility matrices. These matrices estimate how well two fragments fit next to each other. |
| `dataset_generator.py` | Optional utility that takes original images from `data/original`, divides each image into a 4 × 4 grid, shuffles the 16 fragments, and saves the generated sample and its metadata under `data/generated`. |
| `data/` | Stores input images and generated dataset samples. Additional output folders are created automatically when needed. |

### Reconstruction Pipeline

1. **Input:** The GUI receives 16 image fragments selected by the user.
2. **Validation:** The system checks that exactly 16 valid fragments were selected and that they all have the same dimensions.
3. **Preprocessing:** Each fragment is converted into analysis-friendly representations, including grayscale and edge images.
4. **Feature Extraction:** The system extracts ORB features, edge density, edge distributions, and boundary information from the top, bottom, left, and right sides.
5. **Fragment Matching:** The matching module calculates compatibility scores for possible horizontal and vertical neighbors.
6. **Arrangement Search:** The reconstruction module normalizes the matching scores, applies Beam Search, and refines the arrangement using pairwise swaps.
7. **Assembly:** The fragments are placed in the predicted 4 × 4 order and combined into one image.
8. **Output:** The GUI displays the reconstructed image and saves it to the output folder.

## 4. Requirements

- Python 3.10 or later is recommended.
- The following Python packages are required:
  - `numpy`
  - `opencv-python`
  - `Pillow`

The GUI uses Python's built-in `tkinter` library. On most standard Windows Python installations, Tkinter is included.

## 5. Installation

Open a terminal in the project root directory (the folder that contains `gui.py`) and run:

```bash
python -m pip install numpy opencv-python pillow
```

If the `python` command is not recognized on Windows, try:

```bash
py -m pip install numpy opencv-python pillow
```

## 6. How to Run the Project (GUI)

1. Open the project folder in Visual Studio Code.
2. Open the VS Code terminal.
3. Make sure the terminal is currently in the project root directory. This directory must contain `gui.py` and `reconstruction.py`.
4. Run:

```bash
python gui.py
```

On Windows, you can also use:

```bash
py gui.py
```

5. When the application opens, click **Upload Fragments**.
6. Select **exactly 16 image files**. The fragments can be PNG, JPG, JPEG, BMP, TIFF, or WEBP files.
7. Make sure the selected fragments all have the same width and height. The application does not resize fragments to make their dimensions match.
8. Click **Reconstruct Image**.
9. The application displays the uploaded fragments and the reconstructed image. The result is saved as:

```text
reconstruction_output/reconstructed_image.png
```

The output folder is created automatically if it does not already exist.

### Important Input Notes

- Select the 16 individual fragment files, not the original complete image.
- Select all 16 fragments from the same shuffled image.
- The GUI accepts exactly 16 files per reconstruction.
- The order in which files are selected is treated as the input order; the algorithm attempts to determine their correct positions.
- The GUI cannot calculate reconstruction accuracy for manually uploaded fragments because no ground-truth arrangement is provided. It therefore displays accuracy as unavailable.

## 7. Optional: Generate a Dataset

The dataset generator is a separate utility. It is not required to launch the GUI or reconstruct manually uploaded fragments.

### Step 1: Create the input folder

Inside the project directory, create:

```text
data/
└── original/
```

Place one or more original images inside `data/original`. Supported formats include JPG, JPEG, PNG, BMP, TIFF, and WEBP.

### Step 2: Run the dataset generator

From the project root, run:

```bash
python dataset_generator.py
```

Or on Windows:

```bash
py dataset_generator.py
```

By default, the script:

- Reads images from `data/original`.
- Divides each image into 16 fragments (4 × 4).
- Shuffles the fragments.
- Saves each sample under `data/generated`.
- Saves the original image, shuffled fragments, and `metadata.json` for each sample.
- Writes a dataset summary to `data/generated/dataset_summary.json`.

The generator does not resize the source images. If an image's width or height is not divisible by 4, only the extra pixels on the right or bottom edge are cropped so that the image can be divided evenly.

You can change the input directory, output directory, grid size, or random seed with command-line arguments. For example:

```bash
python dataset_generator.py --input-dir data/original --output-dir data/generated --grid-size 4 --seed 42
```

## 8. Troubleshooting

**Error: `Input directory does not exist: data\\original`**

Create the `data/original` folder inside the project root and place at least one supported image in it. Then run `python dataset_generator.py` again. Check that the terminal is in the project root directory.

**Error: `Please select exactly 16 images`**

Select 16 fragment files in the upload dialog. Do not select the complete source image.

**Error: fragment dimensions do not match**

The 16 selected fragments must have identical dimensions. Use fragments produced from the same 4 × 4 split. The reconstruction code intentionally does not resize them automatically.

**Error: `No module named ...`**

Install the missing packages using:

```bash
python -m pip install numpy opencv-python pillow
```

**The GUI does not open**

Make sure you are running the command from the project root and that your Python installation includes Tkinter.

## 9. Technologies Used

- **Python** – Main programming language.
- **OpenCV** – Image loading, processing, edge detection, and ORB feature extraction.
- **NumPy** – Numerical operations and compatibility matrices.
- **Pillow (PIL)** – Displaying image previews in the GUI.
- **Tkinter** – Desktop graphical user interface.

## 10. Run Command Summary

Start the application:

```bash
python gui.py
```

Generate a shuffled dataset (optional):

```bash
python dataset_generator.py
```

Install dependencies:

```bash
python -m pip install numpy opencv-python pillow
```
