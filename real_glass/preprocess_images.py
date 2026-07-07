"""
preprocess_tools.py

Preprocess tool/glass images into 40x40 binary edge outlines using a
neural-net background remover (rembg) for segmentation.

Why this exists:
  Classical thresholding (Otsu/Canny + morphology) is unreliable for shiny,
  translucent, or reflective objects on a near-uniform background. Dark
  parts of the object blend with a black background, specular highlights
  blow out, and morphology can't recover what's been lost. A pretrained
  segmentation network handles all of these cases.

Pipeline (two-pass over the batch):
  Pass 1 -- per image:
    1. Run rembg to get an RGBA image whose alpha channel is the foreground
       mask. Models supported: u2net (default), isnet-general-use (better
       for thin/transparent objects), birefnet-general (heaviest, often
       best on tricky cases).
    2. Threshold alpha at 127, take the largest connected component (drops
       any small false-positive blobs), find its largest contour, fill it,
       crop to its bounding box. Remember the bbox's longest side.
  Between passes:
    3. Determine a SHARED reference size = max longest-side across the batch
       (or a user-supplied value, to lock scale across separate runs).
  Pass 2 -- per image:
    4. Resize the cropped silhouette by (output_size - 2) / reference_size
       -- the SAME factor for every image, so the largest tool spans
       (output_size - 2) and smaller tools end up proportionally smaller.
    5. Pad to NxN centered.
    6. Outline = silhouette - erode(silhouette) -> 1-px-thick edge.

Output: uint8 array, values 0 or 255 (outline pixels = 255).

First-run note:
  rembg downloads model weights (~170MB) on first use to ~/.u2net/. After
  that it runs fully locally and is fast (sub-second per image on CPU).

Usage:
  python preprocess_tools.py /path/to/images
  python preprocess_tools.py /path/to/images --model isnet-general-use
  python preprocess_tools.py /path/to/images --debug-dir debug/

Requires: rembg, onnxruntime, opencv-python, numpy.
Install:  pip install rembg onnxruntime opencv-python numpy
"""

import argparse
import glob
import os

import cv2
import numpy as np


DEFAULT_SIZE = 40
DEFAULT_MODEL = "isnet-general-use"


def _segment_with_rembg(image_path, session):
    """
    Run rembg and return a uint8 binary mask (0/255) of the foreground.
    """
    from rembg import remove

    with open(image_path, "rb") as f:
        input_bytes = f.read()

    # alpha_matting=True gives noticeably cleaner edges on glass/hair-like
    # objects but is ~3x slower. Turn off if you need speed on big batches.
    output_bytes = remove(
        input_bytes,
        session=session,
        alpha_matting=True,
        alpha_matting_foreground_threshold=240,
        alpha_matting_background_threshold=10,
        alpha_matting_erode_size=10,
    )

    arr = np.frombuffer(output_bytes, dtype=np.uint8)
    rgba = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] < 4:
        raise RuntimeError(f"rembg did not return RGBA for {image_path}")

    alpha = rgba[:, :, 3]
    _, mask = cv2.threshold(alpha, 127, 255, cv2.THRESH_BINARY)
    return mask


def _largest_component(mask):
    """Keep only the largest connected component in a binary mask."""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        return mask
    # stats[0] is the background; pick the largest among labels >= 1.
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = 1 + int(np.argmax(areas))
    return np.where(labels == largest, 255, 0).astype(np.uint8)


def _extract_silhouette(image_path, session):
    """
    Segment and crop. Returns:
      cropped:    uint8 (h, w) silhouette cropped to its bounding box
      bbox_size:  max(h, w) of the cropped silhouette in original-image pixels
      mask:       full-resolution rembg binary mask (for debug)
      silhouette: full-resolution filled-contour silhouette (for debug)
    """
    mask = _segment_with_rembg(image_path, session)
    mask = _largest_component(mask)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError(f"Segmentation found no foreground in {image_path}")
    largest = max(contours, key=cv2.contourArea)

    silhouette = np.zeros_like(mask)
    cv2.drawContours(silhouette, [largest], -1, 255, thickness=cv2.FILLED)

    x, y, w, h = cv2.boundingRect(largest)
    cropped = silhouette[y:y + h, x:x + w]
    return cropped, max(w, h), mask, silhouette


def _outline_from_cropped(cropped, output_size, reference_size,
                          debug_dir=None, debug_name=None,
                          original_path=None, full_mask=None, full_silhouette=None):
    """
    Scale a cropped silhouette by (output_size - 2) / reference_size and pad
    to a centered output_size x output_size canvas, then take its outline.

    `reference_size` is shared across all images in the batch -- this is what
    preserves relative size: the image with the largest bbox fills (output_size - 2)
    and everything else is smaller in proportion.
    """
    h, w = cropped.shape
    scale = (output_size - 2) / float(reference_size)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    # Clamp in case rounding pushed us above output_size for the reference image.
    new_w = min(new_w, output_size)
    new_h = min(new_h, output_size) 

    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
    _, resized = cv2.threshold(resized, 140, 255, cv2.THRESH_BINARY)

    canvas = np.zeros((output_size, output_size), dtype=np.uint8)
    yoff = (output_size - new_h) // 2
    xoff = (output_size - new_w) // 2
    canvas[yoff:yoff + new_h, xoff:xoff + new_w] = resized

    eroded = cv2.erode(canvas, np.ones((3, 3), np.uint8), iterations=1)
    outline = cv2.subtract(canvas, eroded)

    if debug_dir is not None and debug_name is not None:
        os.makedirs(debug_dir, exist_ok=True)
        big = cv2.resize(outline, (320, 320), interpolation=cv2.INTER_NEAREST)
        if original_path and os.path.exists(original_path):
            cv2.imwrite(os.path.join(debug_dir, f"{debug_name}_1_input.png"),
                        cv2.imread(original_path)) # type: ignore
        if full_mask is not None:
            cv2.imwrite(os.path.join(debug_dir, f"{debug_name}_2_rembg_mask.png"),
                        full_mask)
        if full_silhouette is not None:
            cv2.imwrite(os.path.join(debug_dir, f"{debug_name}_3_silhouette.png"),
                        full_silhouette)
        cv2.imwrite(os.path.join(debug_dir, f"{debug_name}_4_outline_40x40.png"), outline)
        cv2.imwrite(os.path.join(debug_dir, f"{debug_name}_5_outline_upscaled.png"), big)

    return outline


def preprocess_directory(directory, model=DEFAULT_MODEL,
                         output_size=DEFAULT_SIZE, debug_dir=None,
                         reference_size=None):
    """
    Process every .jpeg/.jpg file in `directory` (case-insensitive).
    Returns dict {basename_without_ext: (N, N) uint8 array}.

    Size handling: all images are scaled by the same factor so that *relative*
    object sizes across the batch are preserved in the 40x40 outputs.
    The scale factor is (output_size - 2) / reference_size, where
    reference_size defaults to the largest bounding-box dimension found
    across the batch (auto). Pass an explicit integer to lock the scale
    across multiple separate runs.

    IMPORTANT: this only reflects real physical size if all images were taken
    at the same camera distance / zoom. With variable framing, the bbox size
    reflects how far the tool was from the camera, not its actual dimensions.
    """
    from rembg import new_session

    paths = []
    for pat in ("*.jpeg", "*.JPEG", "*.jpg", "*.JPG"):
        paths.extend(glob.glob(os.path.join(directory, pat)))
    paths = sorted(set(paths))
    if not paths:
        raise FileNotFoundError(f"No .jpeg/.jpg files found in {directory}")

    session = new_session(model)

    # Pass 1: segment everything and remember its bounding-box size.
    extracted = {}  # name -> (cropped, bbox_size, mask, silhouette, path)
    print("Pass 1/2: segmenting images...")
    for p in paths:
        name = os.path.splitext(os.path.basename(p))[0]
        cropped, bbox_size, mask, sil = _extract_silhouette(p, session)
        extracted[name] = (cropped, bbox_size, mask, sil, p)
        print(f"  {name:30s}  bbox_max_dim = {bbox_size} px")

    # Determine the shared scale reference.
    if reference_size is None:
        reference_size = max(meta[1] for meta in extracted.values())
        print(f"\nReference size (auto, = batch max bbox): {reference_size} px")
    else:
        print(f"\nReference size (user-supplied): {reference_size} px")
    print(f"All images scaled by factor: {(output_size - 2) / reference_size:.4f}")
    print(f"=> the largest object will span (output_size - 2) = "
          f"{output_size - 2} px; smaller objects are proportionally smaller.\n")

    # Pass 2: scale by the SHARED factor, pad, outline.
    print("Pass 2/2: scaling and computing outlines...")
    results = {}
    for name, (cropped, bbox_size, mask, sil, path) in extracted.items():
        results[name] = _outline_from_cropped(
            cropped, output_size, reference_size,
            debug_dir=debug_dir, debug_name=name,
            original_path=path, full_mask=mask, full_silhouette=sil,
        )
    return results


def main():
    parser = argparse.ArgumentParser(
        description=("Preprocess tool/glass images into 40x40 binary edge "
                     "outlines using neural background removal.")
    )
    parser.add_argument("directory", help="Directory containing .jpeg/.jpg images")
    parser.add_argument(
        "-o", "--output", default="tool_outlines.npz",
        help="Output .npz file (default: tool_outlines.npz)"
    )
    parser.add_argument(
        "-s", "--size", type=int, default=DEFAULT_SIZE,
        help=f"Side length of the output array (default: {DEFAULT_SIZE})"
    )
    parser.add_argument(
        "-m", "--model", default=DEFAULT_MODEL,
        help=("rembg model name. Options include: u2net, u2netp, "
              "isnet-general-use (default, good balance), "
              "birefnet-general (heaviest, often best), silueta. "
              f"Default: {DEFAULT_MODEL}")
    )
    parser.add_argument(
        "--reference-size", type=int, default=None,
        help=("Pixel size of the largest expected object (longest bbox "
              "dimension in the original image). All images are scaled by "
              "(size-2)/reference-size so RELATIVE sizes are preserved. "
              "Default: auto-detect from the batch (use the largest "
              "bbox seen). Pass an explicit value to keep the scale "
              "consistent across multiple separate runs.")
    )
    parser.add_argument(
        "--debug-dir", default=None,
        help="If given, save per-image visualizations here."
    )
    args = parser.parse_args()

    results = preprocess_directory(
        args.directory, args.model, args.size, args.debug_dir,
        reference_size=args.reference_size,
    )
    np.savez(args.output, **results)

    print(f"\nSaved {len(results)} arrays to {args.output}")
    for name, arr in results.items():
        print(f"  {name:30s}  shape={arr.shape}  dtype={arr.dtype}  "
              f"outline_pixels={int(np.count_nonzero(arr))}")
    print()
    print("Load later with:")
    print(f"  data = np.load({args.output!r})")
    print("  for name in data.files:")
    print(f"      arr = data[name]   # ({args.size}, {args.size}) uint8, values 0 or 255")


if __name__ == "__main__":
    main()