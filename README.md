# Digital Detective: ORB Feature Extraction & Matching (Cat Edition)

This project completes the **Digital Detective: The Feature Extraction Challenge** assignment using a Scottish Fold cat target image (`cat.jpg`) and a correlated cluttered living-room tabletop scene (`messy_cat.jpg`), analyzed with OpenCV's **ORB (Oriented FAST and Rotated BRIEF)** pipeline.

## Final Result

![Final Result: ORB + Lowe's Ratio Test + RANSAC Localization](outputs/final_result.png)

## Dataset & Image Correlation

- **`cat.jpg`** (`452 × 678 × 3`): Target studio photograph of a Scottish Fold cat.
- **`messy_cat.jpg`** (`800 × 1200 × 3`): Correlated cluttered living-room tabletop scene generated via `scripts/build_scene.py` using GrabCut segmentation (removing the studio backdrop and bottom-left watermark), feathering, `0.92×` scaling, `-6°` rotation, subtle warm lighting shift, and a soft tabletop contact shadow.

## Pipeline & Quantitative Results

1. **Feature Detection & Description (`cv2.ORB_create(nfeatures=500)`)**
   - Detected **500** keypoints (`(500, 32)` 256-bit binary descriptors) on both `cat.jpg` and `messy_cat.jpg`.
   - Visualized the top 5 feature patches (`outputs/feature_patches.png`) and all detected keypoints (`outputs/cat_keypoints.png`).
2. **Baseline Brute-Force Matching (`cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)`)**
   - Total raw cross-checked matches: **135** (Hamming distance range: `12.0` to `77.0`, median `36.0`; Top-20 median `19.0`).
   - Saved top-20 match visualization to `outputs/bf_matches_top20.png`.
3. **False-Positive Filtering & Target Localization**
   - **Lowe's Ratio Test (`d1 < 0.75 * d2`)**: Retained **80** distinctive matches (discarded **55** ambiguous matches).
   - **RANSAC Homography (`cv2.findHomography(..., cv2.RANSAC, 5.0)`)**: Verified **76 / 80** geometric inliers (**95.0% precision**) and projected the green target bounding box onto the cat in `messy_cat.jpg` (`outputs/final_result.png`).

![Baseline Top 20 Matches](outputs/bf_matches_top20.png)

---

## Reflection & Discussion

### 1. Feature Effectiveness
> *Which feature was the most useful for finding the object quickly? Why did it work so well?*

- The most useful features were the **cat's eyes (high-contrast dark pupils against bright fur), pink nose corners, and sharp brown-to-white fur transitions** around the forehead and folded ears.
- These areas produce strong multi-directional intensity corners (high Harris corner scores), making them **distinctive** and **repeatable** across scale, tilt, and lighting changes—contributing almost all **76 RANSAC inliers**.
- Conversely, smooth untextured regions (the dark studio backdrop and uniform white chest fur) yielded virtually **zero** keypoints because neighboring pixels lack sufficient intensity contrast to pass the FAST-9 ring test.

### 2. Ambiguous Features
> *Did you identify any feature that was ambiguous or accidentally matched the wrong object?*

- **Watermark distraction:** Because ORB finds mathematical intensity corners without semantic awareness, the first 5 keypoints in `kp_cat` (`(190, 402)` through `(157, 404)`) all clustered on the **photographer's white signature watermark** at the bottom-left of `cat.jpg`. Since the watermark is absent from `messy_cat.jpg`, those high-contrast strokes cannot contribute to finding the cat.
- **Cluttered scene distractors:** Books, wood grain, ceramic mug edges, and plant leaves in `messy_cat.jpg` produce competing corners (`500` keypoints), causing raw `BFMatcher` to yield **135** matches with distances up to `77.0`.
- **Filtering solution:** Applying **Lowe's Ratio Test (`0.75`)** cut ambiguous matches from **135 → 80**, and **RANSAC** removed the remaining 4 spatial outliers to achieve **76 geometrically consistent inliers (95.0% precision)**.

### 3. Robustness Challenge
> *When the object was rotated, scaled, or the lighting was different, would your features still work?*

We benchmarked `cat.jpg` against six controlled transformations (`nfeatures=500`, Lowe's Ratio `< 0.75`):

| Transformation | ORB Good Matches | SIFT Good Matches | Takeaway |
|---|---:|---:|---|
| **Rotate 30°** | 286 | 283 | Strong invariance via intensity centroid + rBRIEF |
| **Rotate 90°** | 500 | 402 | Axis-aligned rotation preserves all 500 corners |
| **Scale × 0.5** | 141 | 138 | **Hurts ORB the most**: fine fur/detail drops below FAST's `7×7` ring & discrete 8-level pyramid |
| **Brightness +50** | 336 | 365 | BRIEF pairwise comparisons survive uniform shifts, except white fur clipping at `255` |
| **Brightness −40** | 444 | 371 | Darkening avoids saturation clipping, preserving nearly all matches |
| **Gaussian Blur 9×9** | 260 | 101 | Smoothing weakens sharp pixel transitions needed by FAST |

Across all tests, ORB ran in **~4–11 ms**, roughly **5×–14× faster** than SIFT (**~22–152 ms**).

![Robustness Chart](outputs/robustness_chart.png)

---

## Project Structure

```text
digital-detective-orb-cat/
├── Digital_Detective_Lab_Cat.ipynb   # Main executed ORB lab notebook
├── cat.jpg                           # Target object image
├── messy_cat.jpg                     # Correlated cluttered scene image
├── scripts/
│   ├── build_scene.py                # Reproducible scene compositor (GrabCut + transform + shadow)
│   └── generate_notebook.py          # Notebook generator & nbclient runner
├── outputs/
│   ├── final_result.png              # Upload-ready final result image (Lowe's Ratio + RANSAC + Box)
│   ├── bf_matches_top20.png          # Baseline BFMatcher top-20 matches
│   ├── feature_patches.png           # Top 5 keypoint locations & 30x30 patches
│   ├── cat_keypoints.png             # All 500 ORB keypoints on cat.jpg
│   ├── robustness_chart.png          # ORB vs SIFT stress-test chart
│   └── room_bg.jpg                   # Base living-room tabletop background
├── requirements.txt
└── README.md
```

## How to Reproduce

```bash
pip install -r requirements.txt
jupyter notebook Digital_Detective_Lab_Cat.ipynb
```
