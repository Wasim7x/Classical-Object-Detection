# Classical Object Detection: Apples and Oranges

A lightweight detector that finds and labels apples and oranges in a photo using classical
computer vision with OpenCV. It uses no deep learning, no pre-trained models and no cloud APIs,
and runs on a CPU.

## Problem statement

Detect several apples and oranges in a single image (about 4–5 of each) under these constraints:

- no labelled training data and no time to train a model;
- pre-trained detectors (YOLO, SSD, Faster R-CNN, DETR, SAM, VLMs and similar) are not allowed;
- the solution should be light enough for an edge device.

The approach relies on colour, shape and simple geometry instead of learned features.

## Key features

- HSV colour segmentation with separate apple (red, yellow, green) and orange masks.
- Correct handling of red, whose hue wraps around 0 in HSV.
- Separation of touching fruits using distance-transform peaks.
- Rule-based classification into **Apple**, **Orange** or **Unknown**, with an explanation for each decision.
- Bounding boxes, object IDs, rule-based scores and class counts.
- Segmentation mask view for debugging.
- Optional evaluation (precision, recall, F1) against ground-truth boxes you provide.
- FastAPI web interface (with interactive API docs) and a command-line mode.
- All thresholds in one configuration file.

## Computer vision pipeline

1. **Load and validate** a JPG, JPEG or PNG image (extension, file signature, size and decoding are checked).
2. **Preprocess**: resize so the longest side is at most 800 px (aspect ratio kept), apply a
   Gaussian blur, and convert BGR to HSV. The original image is kept unchanged for drawing.
3. **Segment by colour**: threshold HSV ranges for each colour family, then build an apple mask
   and an orange mask. The union is cleaned with morphological opening and closing, and enclosed
   holes such as specular highlights are filled.
4. **Find objects**: each blob's distance transform is searched for peaks. A peak becomes a
   separate object only if the blob narrows to a "neck" between peaks, which is how touching
   fruits look. Pixels go to the nearest peak circle. Thin leaks (table edges, stems) are trimmed,
   each region is smoothed with an opening sized to its radius, and regions outside the area
   limits are dropped.
5. **Extract features**: area, perimeter, bounding box, aspect ratio, circularity, solidity,
   extent, mean HSV, the share of each colour family and the dominant colour.
6. **Classify**: regions with too little fruit colour, or a shape that is not round enough, are
   **Unknown**. Otherwise a score combines the apple/orange colour share (main cue) with
   circularity (small cue, since oranges tend to be rounder). A weak best score also gives
   **Unknown**. Scores are rule-based, not calibrated probabilities.
7. **Output**: duplicate boxes are removed, IDs are assigned in reading order, and boxes are
   scaled back to original-image pixels and drawn.

## Project structure

```text
Classical-Object-Detection/
├── app.py                     # FastAPI routes and the /api/detect endpoint
├── run.py                     # Entry point: web server or command-line mode
├── config/
│   └── settings.py            # All thresholds and application settings
├── src/
│   ├── image_loader.py        # Loading and validation
│   ├── preprocessing.py       # Resize, blur, BGR -> HSV
│   ├── segmentation.py        # HSV masks and morphology
│   ├── contour_detection.py   # Contours, splitting touching objects, area filter
│   ├── feature_extraction.py  # Shape and colour features
│   ├── classifier.py          # Rule-based Apple / Orange / Unknown
│   ├── detection.py           # Full pipeline and result aggregation
│   ├── visualization.py       # Boxes, labels, mask view, image encoding
│   ├── evaluation.py          # Precision / recall / F1 against ground truth
│   ├── geometry.py            # Bounding-box helpers (IoU, scaling)
│   └── labels.py              # Class names and counting
├── templates/index.html       # Web page
├── static/css/style.css
├── static/js/script.js
├── input/
│   ├── sample_image.jpg       # Synthetic sample scene (see below)
│   └── sample_ground_truth.json
├── output/                    # Results from the command-line mode
├── tools/generate_sample_image.py
├── tests/                     # pytest unit tests
├── requirements.txt
└── pytest.ini
```

## Technologies and packages

| Package | Purpose |
| --- | --- |
| Python 3.10+ | Language (tested with Python 3.14) |
| `opencv-python-headless` | Colour conversion, thresholding, morphology, distance transform, contours, drawing |
| `numpy` | Array operations and feature calculations |
| `fastapi` | Web framework for the HTML interface and the detection API |
| `uvicorn` | ASGI server that runs the FastAPI app |
| `python-multipart` | Parses image uploads |
| `Jinja2` | Renders the HTML page |
| `pytest` | Unit tests |
| `httpx2` | HTTP client used by FastAPI's test client |

The frontend uses plain HTML, CSS and JavaScript with no frameworks.

## Installation

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If `python` is not found on Windows, use `py` instead (for example `py -m venv .venv`).

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the project

Run these from the project root with the virtual environment active.

Start the web interface, then open <http://127.0.0.1:5000>:

```bash
python run.py
```

Use `python run.py --port 8000` to pick another port, or `--host 0.0.0.0` to allow access from
other devices on your network. Add `--debug` to restart the server automatically when the code
changes.

Interactive API documentation for `POST /api/detect` is served at <http://127.0.0.1:5000/docs>.

Process one image from the command line. The annotated image, mask and JSON report are saved to
`output/`:

```bash
python run.py --image input/sample_image.jpg
```

Process and evaluate against ground-truth boxes:

```bash
python run.py --image input/sample_image.jpg --ground-truth input/sample_ground_truth.json
```

Run the tests:

```bash
python -m pytest
```

## Using the web interface

1. Click **Choose an image** or drag a JPG, JPEG or PNG file (up to 10 MB) onto the upload area.
2. Check the preview, then click **Detect Objects**. A loading indicator shows while the image is processed.
3. Review the summary (total, apples, oranges, unknown), the original and annotated images, and
   the details table (ID, class, score, box coordinates, dominant colour, circularity, notes).
4. Open **Show segmentation mask** to see which pixels were treated as apple or orange colour.
5. Click **Download annotated image** to save the result, or **Clear** to start again.

Uploaded images are processed in memory and are not saved on the server.

## Input and output example

`input/sample_image.jpg` is a **synthetic** scene rendered by `tools/generate_sample_image.py`.
It is not a photograph. It contains 5 apples and 5 oranges with shading, highlights, stems, a
leaf, cast shadows and touching pairs. Because the generator knows where each fruit is,
`input/sample_ground_truth.json` holds exact boxes. Run `python tools/generate_sample_image.py`
to recreate both files.

| Input | Output |
| --- | --- |
| ![Sample input](input/sample_image.jpg) | ![Annotated output](output/sample_image_annotated.jpg) |

The segmentation mask is saved as `output/sample_image_mask.png`, and the per-object details as
`output/sample_image_detections.json`.

On this synthetic sample, the evaluation command above finds and correctly labels all 10 fruits.
The sample was used while calibrating the thresholds, so treat this as a sanity check, not as
evidence of accuracy on real photos.

### Using your own image

Put a JPG or PNG in `input/` and run `python run.py --image input/your_photo.jpg`, or upload it in
the web interface. To measure precision and recall, create a JSON file with boxes in
original-image pixels:

```json
{"objects": [{"label": "apple", "bbox": [x, y, width, height]},
             {"label": "orange", "bbox": [x, y, width, height]}]}
```

Then pass it with `--ground-truth`. A detection counts as correct when its box overlaps a
ground-truth box with IoU ≥ 0.5 and has the same label. Without ground truth, the project reports
counts only.

## Configuring HSV thresholds

All parameters are in `config/settings.py`. OpenCV HSV uses Hue 0–179, Saturation 0–255, Value 0–255.

```python
apple_ranges = (
    HSVRange("red", lower=(165, 90, 40), upper=(8, 255, 255)),  # lower hue > upper hue: wraps around 0
    HSVRange("yellow", lower=(23, 90, 70), upper=(34, 255, 255)),
    HSVRange("green", lower=(35, 60, 40), upper=(85, 255, 255)),
)
orange_ranges = (HSVRange("orange", lower=(9, 160, 120), upper=(22, 255, 255)),)
```

To calibrate for your images:

1. Run your image and open the segmentation mask (in the web interface, or `output/*_mask.png`).
2. **Fruit missing or full of holes:** lower the S or V minimum of its colour range, or widen the hue range.
3. **Background in the mask** (for example a wooden table appearing as orange): raise the S or V minimum.
4. **Touching fruits merged:** raise `neck_ratio`. **One fruit split in two:** lower `neck_ratio`.
5. **Small or large objects ignored:** adjust `min_area_ratio` and `max_area_ratio`
   (fractions of the processed image area).
6. **Too many or too few Unknown results:** adjust the shape limits (`min_circularity`,
   aspect ratio, `min_solidity`) and `min_confidence`.

## Limitations

- Colour drives the decision. Yellow or orange-blushed apples, russet (brownish) apples and
  similar fruits such as tangerines or lemons can be missed or mislabelled.
- Backgrounds with fruit-like colours (wooden tables, brass bowls, nuts, red cloth) can leak into
  the masks. The default orange range is strict for this reason, which can also drop the darkest
  parts of an orange.
- Fixed thresholds assume reasonable lighting. Dark, colour-graded or strongly tinted photos
  usually fail.
- Splitting assumes roughly round objects. Dense piles, heavy occlusion and very small fruits
  next to large ones may be merged or missed.
- Circularity barely separates apples from oranges in real photos, so the shape cue has a small weight.
- The included sample is synthetic, so real-world accuracy has not been measured.

## Future improvements

- Optional brightness normalisation (for example CLAHE on the V channel) for dim photos.
- A texture cue (orange peel is dimpled, apple skin is smooth and glossy).
- Automatic background colour estimation from the image border.
- Hough-circle verification for round objects.
- A small calibration tool that suggests HSV ranges from clicked sample pixels.
- A set of annotated real photos for measuring accuracy.
