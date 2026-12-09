============================================================================
# animl-shiny
============================================================================

## Required packages:
   install.packages(c("shiny", "shinyFiles", "DT", "fs", "magick"))
   install.packages("animl")   # or devtools::install_github("conservationtechlab/animl")

## To run the app locally:
```r
library(shiny)
runApp()
```

Pipeline UI, built one step at a time:
   Step 1: select a folder of camera trap images/videos, then run
           animl::build_file_manifest() on it and preview the result.
   Step 2: pick how many frames to pull per video, then run
           animl::extract_frames() against that manifest.
   Step 3: select a detector model file, then run animl::detect()
           (via load_detector() + parse_detections()) against the
           results so far, adding bounding boxes, confidence scores,
           and (if a class list is provided) real category labels.
   Step 4 (preview): click a row in the results table to view that
           image with its bounding box drawn on it.

The manifest (a table of every image/video file found, plus EXIF metadata
like timestamps) from Step 1 is the input Step 2 needs; Step 2's output
(or Step 1's, if there were no videos) feeds Step 3. Later pipeline
steps -- sequence-based classification -- will build on Step 3's output
the same way.

NOTE: saving intermediate outputs to disk (out_file / out_dir args,
WorkingDirectory()'s save-file locations) is intentionally left out of
these helpers for now -- that's a separate concern to design properly
later, rather than something to bolt on ad hoc here.

## DETECTOR MODEL_TYPE 
IMPORTANT, found by reading animl-py's own detect.py source directly:

   animl-py's _convert_detections() silently does `category[j] += 1`
   whenever model_type is one of the real MegaDetector variants
   ("mdv5", "mdv6", "mdv1000-*"). This exists because real MegaDetector
   reserves category 0 for "empty" and starts real classes at 1. A
   CUSTOM-TRAINED model (like sdzwa_buow_detector_2026.pt) is NOT
   MegaDetector and was never trained with that convention -- its class
   list is 0-indexed (0=bird, 1=bobcat, 2=cattle, ...). Loading it with
   model_type="mdv6" silently shifted every category by +1 before we
   ever saw it.

   Per load_detector()'s own docstring: "for yolo models v6+, use
   'yolo', for v5, use 'yolovv5'". Custom (non-MegaDetector) models
   should use "yolo" (v6+) or "yolov5" (v5) -- NOT "mdv5"/"mdv6", which
   are reserved for genuine MegaDetector releases.

# CATEGORY LABELS
detect() has a native `category_map` parameter (a
dict of {category_id: label}) applied directly during detection.
IMPORTANT: category_map must NEVER be NULL or a bare empty R list() --
detect()'s own source unconditionally calls category_map.items() near
the top of the function, crashing with "'NoneType' object has no
attribute 'items'" on None, and an empty unnamed R list() is
ambiguous when converted by reticulate (could become a Python list,
which also lacks .items()). reticulate::dict() sidesteps both issues.
For genuine MegaDetector models (mdv5/mdv6/mdv1000-*) run without a
custom class list, default_md_category_map() supplies MD's own
standard empty/animal/person/vehicle categories -- confirmed working
against a real md_v5a.0.0.pt file.

# CONFIDENCE FILTERING -- detect() also has a native
`confidence_threshold` parameter that drops weak detections before
they're even returned; an image with nothing surviving that threshold
comes back as category_label = "empty" natively.

RESIZE DIMENSIONS -- MDv5/YOLOv5 requires a SQUARE input (the
documented MegaDetector v5 standard is 1280x1280, confirmed against
animl-py's own MEGADETECTORv5_SIZE constant). Our custom YOLO11 model
runs fine at native resolution (2048x1440, non-square). Passing a
non-square resize to MDv5 throws a PyTorch tensor-shape-mismatch
error from deep inside the model -- resize dimensions are chosen
based on model_type in the server code below, not hardcoded.

VIDEO FRAME PREVIEW -- IMPORTANT, found by reading animl-py's source
directly (get_frame_as_image() in the Python package):

   extract_frames() does NOT reliably write extracted still images to
   disk in every installation/version -- confirmed by direct testing,
   a folder with successfully-detected video frames had zero .jpg
   files anywhere on disk. Detection itself still works because
   frames are read directly from the video in-memory, not from a
   saved file. animl-py exposes this same mechanism as a public
   function: get_frame_as_image(video_path, frame) -- uses OpenCV
   (cv2.VideoCapture + cap.set(CAP_PROP_POS_FRAMES, frame)) to seek to
   a specific frame and return it as an RGB array, no disk file
   needed. Our preview calls this directly via reticulate instead of
   guessing at an extracted-file naming convention that isn't
   reliable. See get_video_frame_path().

## COUNTING / CHICK EMERGENCE TRACKING
Requires the feature/counting-wrappers branch of animl-r.
sequence_calculation() and count_detections() are called directly
through animl-r's R wrappers.
# ============================================================================