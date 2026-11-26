"""Generate and execute Digital_Detective_Lab_Cat.ipynb."""

import os
import nbformat as nbf
from nbclient import NotebookClient


REFLECTION_MD = """## Step 6: Reflection & Discussion

Based on the *Digital Detective: The Feature Extraction Challenge* reflection prompts and our experimental outputs above:

### 1. Feature Effectiveness — Which features were most useful and why?
- **Most reliable features on the cat:** Looking at `outputs/cat_keypoints.png`, `outputs/bf_matches_top20.png`, and `outputs/final_result.png`, ORB's **Oriented FAST** detector densely clustered keypoints around the **cat's eyes (dark pupils against bright sclera/fur), pink nose corners, and high-contrast brown-to-white fur boundaries** along the forehead, folded ears, and cheeks. These regions exhibit sharp local intensity changes in multiple directions (high Harris corner scores), making them both **distinctive** and **repeatable** across `cat.jpg` and `messy_cat.jpg` (`76` RANSAC geometric inliers with `95.0%` precision after Lowe's ratio test).
- **Least useful regions:** Smooth, untextured regions—such as the dark studio backdrop and the uniform bright white chest fur—produced almost **zero** keypoints, because neighboring pixels have nearly identical intensity values and fail the FAST-9 ring threshold test (`I_p ± t`).

### 2. Ambiguous Features — Which features were ambiguous or caused false matches?
- **Non-semantic distraction (Watermark):** Because ORB operates purely on mathematical pixel gradients rather than semantic meaning, the first 5 keypoints in `kp_cat` (`(190, 402)`, `(194, 407)`, `(179, 407)`, `(181, 406)`, `(157, 404)` shown in `outputs/feature_patches.png`) all fired on the **photographer's white signature watermark** in the bottom-left of `cat.jpg`. When that watermark was excluded from `messy_cat.jpg`, those descriptors could no longer match the true object.
- **Cluttered background & repetitive textures:** In `messy_cat.jpg`, books (*Norwegian Wood*, *The Goldfinch*), wood grain, cushions, and potted plant leaves generate hundreds of competing corners (`500` scene keypoints). Baseline `BFMatcher(crossCheck=True)` produced **`135` raw matches**, many of which were weak or ambiguous pairs (distances up to `77.0`).
- **How filtering solved it:** Applying **Lowe's Ratio Test (`d1 < 0.75 * d2`)** pruned `135` raw matches down to **`80` strong matches** by rejecting pairs whose best match was not clearly better than the runner-up. Running **RANSAC Homography** then filtered out the remaining `4` spatial outliers, leaving **`76` geometrically consistent inliers (`95.0%` precision)** that accurately boxed the tilted, scaled cat on the wooden table.

### 3. Robustness Challenge — How do rotation, scale, brightness, and blur affect ORB?
From our controlled stress-test on `cat.jpg` (matching `cat.jpg` against transformed copies with `nfeatures=500` and Lowe's Ratio `< 0.75`):

| Transformation | ORB Good Matches | ORB Time (ms) | SIFT Good Matches | SIFT Time (ms) |
|---|---:|---:|---:|---:|
| **Rotate 30°** | 286 | ~11 ms | 283 | ~152 ms |
| **Rotate 90°** | 500 | ~9 ms | 402 | ~61 ms |
| **Scale × 0.5** | 141 | ~4 ms | 138 | ~22 ms |
| **Brightness +50** | 336 | ~10 ms | 365 | ~51 ms |
| **Brightness −40** | 444 | ~10 ms | 371 | ~56 ms |
| **Gaussian Blur 9×9** | 260 | ~6 ms | 101 | ~41 ms |

*(Exact per-run millisecond timings are printed in Cell 10 above and plotted in `outputs/robustness_chart.png`.)*

- **What hurts ORB the most — Scale × 0.5 (and heavy Blur):** Downscaling by `0.5×` caused the steepest drop for ORB (`141` matches), because halving resolution erases fine fur texture and compresses small corners below the `7×7` FAST ring, while ORB's discrete 8-level pyramid (`scaleFactor=1.2`) offers only partial scale invariance compared to continuous scale-space pyramids. **Gaussian Blur (9×9)** also cut matches sharply (`260` for ORB; `101` for SIFT) by flattening the sharp pixel-intensity transitions required by FAST.
- **Why ORB handles rotation well (`500` at 90°, `286` at 30°):** ORB computes each keypoint's dominant angle $\\theta = \\text{atan2}(m_{01}, m_{10})$ via the **intensity centroid** and steers the 256 learned BRIEF pixel-pair tests using $R(\\theta)$ (**rBRIEF**).
- **Why ORB handles moderate lighting shifts well (`444` at −40, `336` at +50):** BRIEF descriptors only compare binary inequalities ($p(x) < p(y)$), which stay invariant under uniform brightness offsets—unless bright regions (like the cat's white chest) clip/saturate at `255` under `+50`, which removes contrast differences.
- **Speed advantage:** Across all six transformations, ORB ran in **~4–11 ms**, roughly **5×–14× faster** than SIFT (**~22–152 ms**).
"""


def build_notebook(reflection_md: str = REFLECTION_MD) -> nbf.NotebookNode:
    """Create the Digital Detective ORB notebook structure."""
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.14"}

    cells = []

    # Cell 0: Title
    cells.append(nbf.v4.new_markdown_cell(
        "# Digital Detective: Feature Extraction Challenge (Cat Edition)\n"
        "This interactive notebook uses the **ORB (Oriented FAST and Rotated BRIEF)** computer vision algorithm "
        "to detect, describe, and match visual features of a Scottish Fold cat (`cat.jpg`) inside a cluttered "
        "living-room tabletop scene (`messy_cat.jpg`), followed by **Lowe's Ratio Test**, **RANSAC homography localization**, "
        "a **robustness stress-test**, and **Reflection & Discussion**."
    ))

    # Cell 1: Imports & Helper
    cells.append(nbf.v4.new_code_cell(
        "import os\n"
        "import time\n"
        "import cv2\n"
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n\n"
        "os.makedirs('outputs', exist_ok=True)\n\n"
        "# Helper function to display (and optionally save) images properly in Jupyter/Colab\n"
        "def show_img(title, img, save_path=None, cmap=None):\n"
        "    fig = plt.figure(figsize=(12, 8))\n"
        "    if img.ndim == 2:\n"
        "        plt.imshow(img, cmap=cmap or 'gray')\n"
        "    else:\n"
        "        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))\n"
        "    plt.title(title, fontsize=14, fontweight='bold')\n"
        "    plt.axis('off')\n"
        "    plt.tight_layout()\n"
        "    if save_path:\n"
        "        fig.savefig(save_path, dpi=150, bbox_inches='tight')\n"
        "    plt.show()"
    ))

    # Cell 2: Step 1 Markdown
    cells.append(nbf.v4.new_markdown_cell(
        "## Step 1: Load and Prepare Images\n"
        "Load the target object (`cat.jpg`) and the correlated cluttered scene (`messy_cat.jpg`), "
        "then convert both to grayscale because ORB feature detection operates on pixel intensity gradients."
    ))

    # Cell 3: Step 1 Code
    cells.append(nbf.v4.new_code_cell(
        "# Load the target image and the cluttered scene\n"
        "img_cat = cv2.imread('cat.jpg')\n"
        "img_messy_cat = cv2.imread('messy_cat.jpg')\n\n"
        "if img_cat is None or img_messy_cat is None:\n"
        "    raise FileNotFoundError('Could not load cat.jpg or messy_cat.jpg in the current directory.')\n\n"
        "# Convert to grayscale (feature extraction works on intensity, not color)\n"
        "gray_cat = cv2.cvtColor(img_cat, cv2.COLOR_BGR2GRAY)\n"
        "gray_messy_cat = cv2.cvtColor(img_messy_cat, cv2.COLOR_BGR2GRAY)\n\n"
        "print(f'Target image shape (cat.jpg):       {img_cat.shape}')\n"
        "print(f'Scene image shape  (messy_cat.jpg): {img_messy_cat.shape}')\n"
        "print('Images successfully loaded and converted to grayscale.')\n\n"
        "show_img('Target Object: The Cat (cat.jpg)', img_cat)\n"
        "show_img('Target Object (Grayscale)', gray_cat, cmap='gray')\n"
        "show_img('Cluttered Scene: Living-Room Tabletop (messy_cat.jpg)', img_messy_cat)"
    ))

    # Cell 4: Step 2 Markdown
    cells.append(nbf.v4.new_markdown_cell(
        "## Step 2: Extract Features using ORB\n"
        "ORB detects distinctive corners across an 8-level scale pyramid using **Oriented FAST**, ranks them with the "
        "Harris corner score, assigns an orientation via the **intensity centroid**, and computes a **256-bit (32-byte) Rotated BRIEF** descriptor for each keypoint."
    ))

    # Cell 5: Step 2 Code
    cells.append(nbf.v4.new_code_cell(
        "# Initialize the ORB detector (finding up to 500 features)\n"
        "orb = cv2.ORB_create(nfeatures=500)\n\n"
        "# Detect keypoints and compute descriptors\n"
        "kp_cat, des_cat = orb.detectAndCompute(gray_cat, None)\n"
        "kp_messy_cat, des_messy_cat = orb.detectAndCompute(gray_messy_cat, None)\n\n"
        "print(f'Cat keypoints detected:   {len(kp_cat)}, descriptor shape: {des_cat.shape} (32 bytes = 256 bits)')\n"
        "print(f'Scene keypoints detected: {len(kp_messy_cat)}, descriptor shape: {des_messy_cat.shape}')\n\n"
        "# Setup a figure with 6 subplots (1 large for the main image, 5 small for the patches)\n"
        "fig, axes = plt.subplots(1, 6, figsize=(20, 5), gridspec_kw={'width_ratios': [3, 1, 1, 1, 1, 1]})\n"
        "img_cat_annotated = img_cat.copy()\n"
        "offset = 15  # 15 pixels in every direction creates a 30x30 patch\n\n"
        "print('\\nTop 5 ORB Keypoints on cat.jpg:')\n"
        "for i in range(5):\n"
        "    kp = kp_cat[i]\n"
        "    x, y = int(kp.pt[0]), int(kp.pt[1])\n"
        "    print(f'  Feature {i+1}: (x={x}, y={y}), angle={kp.angle:.1f} deg, octave={kp.octave}, response={kp.response:.6f}')\n\n"
        "    # Draw a numbered blue circle on the main image at the keypoint location\n"
        "    cv2.circle(img_cat_annotated, (x, y), offset, (255, 0, 0), 2)\n"
        "    cv2.putText(img_cat_annotated, str(i + 1), (x - 10, y - 20),\n"
        "                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)\n\n"
        "    patch = img_cat[max(0, y - offset) : min(img_cat.shape[0], y + offset),\n"
        "                    max(0, x - offset) : min(img_cat.shape[1], x + offset)]\n"
        "    axes[i + 1].imshow(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB))\n"
        "    axes[i + 1].set_title(f'Feature {i+1}', fontsize=12, fontweight='bold')\n"
        "    axes[i + 1].axis('off')\n\n"
        "axes[0].imshow(cv2.cvtColor(img_cat_annotated, cv2.COLOR_BGR2RGB))\n"
        "axes[0].set_title('Cat Image with Top 5 Feature Locations', fontsize=13, fontweight='bold')\n"
        "axes[0].axis('off')\n\n"
        "plt.tight_layout()\n"
        "fig.savefig('outputs/feature_patches.png', dpi=150, bbox_inches='tight')\n"
        "plt.show()\n\n"
        "# Visualize all keypoints found on the cat\n"
        "img_cat_kp = cv2.drawKeypoints(img_cat, kp_cat, None, color=(0, 255, 0), flags=0)\n"
        "show_img(\"Cat Keypoints (The Computer's Clues)\", img_cat_kp, save_path='outputs/cat_keypoints.png')"
    ))

    # Cell 6: Step 3 & 4 Markdown
    cells.append(nbf.v4.new_markdown_cell(
        "## Step 3 & 4: Match Features, Filter False Positives, and Localize the Target\n"
        "First, we run the baseline **Brute-Force Matcher** (`BFMatcher` with `NORM_HAMMING` and `crossCheck=True`). "
        "Next, we apply **Lowe's Ratio Test** (`d1 < 0.75 * d2`) and **RANSAC homography verification** to eliminate ambiguous matches "
        "and draw the localized bounding box of the cat inside the cluttered scene."
    ))

    # Cell 7: Step 3 Baseline BFMatcher
    cells.append(nbf.v4.new_code_cell(
        "# Baseline Brute-Force Matcher (Hamming distance for ORB binary descriptors)\n"
        "bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)\n"
        "matches = sorted(bf.match(des_cat, des_messy_cat), key=lambda x: x.distance)\n\n"
        "all_dists = [m.distance for m in matches]\n"
        "top20_dists = [m.distance for m in matches[:20]]\n"
        "print(f'Total features matched (BFMatcher crossCheck=True): {len(matches)}')\n"
        "print(f'All match Hamming distances   -> min: {min(all_dists):.1f}, median: {np.median(all_dists):.1f}, max: {max(all_dists):.1f}')\n"
        "print(f'Top-20 match Hamming distances -> min: {min(top20_dists):.1f}, median: {np.median(top20_dists):.1f}, max: {max(top20_dists):.1f}')\n\n"
        "# Draw the top 20 best matches\n"
        "img_matches = cv2.drawMatches(\n"
        "    img_cat, kp_cat,\n"
        "    img_messy_cat, kp_messy_cat,\n"
        "    matches[:20], None,\n"
        "    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS\n"
        ")\n"
        "show_img('Baseline Feature Matches (Top 20 via BFMatcher)', img_matches, save_path='outputs/bf_matches_top20.png')"
    ))

    # Cell 8: Step 4 Lowe's Ratio Test + RANSAC + Final Result Image
    cells.append(nbf.v4.new_code_cell(
        "# k-NN matching (k=2) for Lowe's Ratio Test\n"
        "bf_knn = cv2.BFMatcher(cv2.NORM_HAMMING)\n"
        "knn_matches = bf_knn.knnMatch(des_cat, des_messy_cat, k=2)\n\n"
        "ratio_thresh = 0.75\n"
        "good_matches = [\n"
        "    pair[0] for pair in knn_matches\n"
        "    if len(pair) == 2 and pair[0].distance < ratio_thresh * pair[1].distance\n"
        "]\n"
        "good_matches = sorted(good_matches, key=lambda x: x.distance)\n\n"
        "print(f'Matches after Lowe\\'s Ratio Test (< {ratio_thresh}): {len(good_matches)}')\n\n"
        "# Geometric verification using RANSAC Homography\n"
        "img_scene_box = img_messy_cat.copy()\n"
        "inlier_matches = []\n"
        "if len(good_matches) >= 4:\n"
        "    src_pts = np.float32([kp_cat[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)\n"
        "    dst_pts = np.float32([kp_messy_cat[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)\n"
        "    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)\n"
        "    matches_mask = mask.ravel().tolist() if mask is not None else []\n"
        "    inlier_matches = [m for m, keep in zip(good_matches, matches_mask) if keep]\n\n"
        "    if H is not None:\n"
        "        # Project the cat ROI bounds onto the cluttered scene\n"
        "        cat_roi_corners = np.float32([[180, 45], [180, 425], [550, 425], [550, 45]]).reshape(-1, 1, 2)\n"
        "        projected_corners = cv2.perspectiveTransform(cat_roi_corners, H)\n"
        "        cv2.polylines(img_scene_box, [np.int32(projected_corners)], isClosed=True,\n"
        "                      color=(0, 230, 64), thickness=4, lineType=cv2.LINE_AA)\n"
        "        # Place clean label pill near the top-right corner of the detected box (away from match lines)\n"
        "        tr_pt = tuple(np.int32(projected_corners[3][0]))\n"
        "        label = 'Detected Target: Cat'\n"
        "        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)\n"
        "        lx = min(img_scene_box.shape[1] - tw - 16, max(10, tr_pt[0] - tw + 10))\n"
        "        ly = max(th + 16, tr_pt[1] - 10)\n"
        "        cv2.rectangle(img_scene_box, (lx - 8, ly - th - 8), (lx + tw + 8, ly + 8), (0, 180, 50), -1)\n"
        "        cv2.putText(img_scene_box, label, (lx, ly),\n"
        "                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)\n\n"
        "inlier_rate = (100.0 * len(inlier_matches) / len(good_matches)) if good_matches else 0.0\n"
        "print(f'RANSAC geometric inliers: {len(inlier_matches)} / {len(good_matches)} ({inlier_rate:.1f}% precision)')\n\n"
        "# Draw verified RANSAC inlier matches + localized bounding box\n"
        "img_final = cv2.drawMatches(\n"
        "    img_cat, kp_cat,\n"
        "    img_scene_box, kp_messy_cat,\n"
        "    inlier_matches[:30], None,\n"
        "    matchColor=(0, 230, 64),\n"
        "    singlePointColor=None,\n"
        "    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS\n"
        ")\n\n"
        "fig = plt.figure(figsize=(16, 8))\n"
        "plt.imshow(cv2.cvtColor(img_final, cv2.COLOR_BGR2RGB))\n"
        "plt.title(\n"
        "    f'Digital Detective Final Result (ORB + Lowe\\'s Ratio Test + RANSAC)\\n'\n"
        "    f'Raw BF Matches: {len(matches)}  |  Ratio Test (<0.75): {len(good_matches)}  |  '\n"
        "    f'RANSAC Inliers: {len(inlier_matches)} ({inlier_rate:.1f}% precision)  |  Showing Top 30 Inliers',\n"
        "    fontsize=13, fontweight='bold', pad=12\n"
        ")\n"
        "plt.axis('off')\n"
        "plt.tight_layout()\n"
        "fig.savefig('outputs/final_result.png', dpi=160, bbox_inches='tight')\n"
        "plt.show()"
    ))

    # Cell 9: Step 5 Markdown
    cells.append(nbf.v4.new_markdown_cell(
        "## Step 5: Robustness Challenge Experiment (Rotation, Scale, Lighting & Blur)\n"
        "To answer **Reflection Question 3**, we stress-test ORB against controlled transformations of `cat.jpg` "
        "(rotation, downscaling, brightness shifts, and Gaussian blur) and compare match counts and runtime against **SIFT**."
    ))

    # Cell 10: Step 5 Code
    cells.append(nbf.v4.new_code_cell(
        "def rotate_image_bound(img, angle):\n"
        "    h, w = img.shape[:2]\n"
        "    cx, cy = w / 2.0, h / 2.0\n"
        "    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)\n"
        "    cos = abs(M[0, 0])\n"
        "    sin = abs(M[0, 1])\n"
        "    nw = int(h * sin + w * cos)\n"
        "    nh = int(h * cos + w * sin)\n"
        "    M[0, 2] += (nw / 2.0) - cx\n"
        "    M[1, 2] += (nh / 2.0) - cy\n"
        "    return cv2.warpAffine(img, M, (nw, nh), borderMode=cv2.BORDER_REPLICATE)\n\n"
        "transforms = [\n"
        "    ('Rotate 30 deg',       rotate_image_bound(gray_cat, 30)),\n"
        "    ('Rotate 90 deg',       cv2.rotate(gray_cat, cv2.ROTATE_90_CLOCKWISE)),\n"
        "    ('Scale x 0.5',         cv2.resize(gray_cat, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)),\n"
        "    ('Brightness +50',      cv2.add(gray_cat, np.full_like(gray_cat, 50))),\n"
        "    ('Brightness -40',      cv2.subtract(gray_cat, np.full_like(gray_cat, 40))),\n"
        "    ('Gaussian Blur 9x9',   cv2.GaussianBlur(gray_cat, (9, 9), 0)),\n"
        "]\n\n"
        "orb_test = cv2.ORB_create(nfeatures=500)\n"
        "sift_test = cv2.SIFT_create(nfeatures=500)\n"
        "bf_orb = cv2.BFMatcher(cv2.NORM_HAMMING)\n"
        "bf_sift = cv2.BFMatcher(cv2.NORM_L2)\n\n"
        "kp_o0, des_o0 = orb_test.detectAndCompute(gray_cat, None)\n"
        "kp_s0, des_s0 = sift_test.detectAndCompute(gray_cat, None)\n\n"
        "results = []\n"
        "print(f\"{'Transformation':<20} | {'ORB Good':>8} | {'ORB ms':>8} | {'SIFT Good':>9} | {'SIFT ms':>8}\")\n"
        "print('-' * 65)\n\n"
        "for label, img_t in transforms:\n"
        "    t0 = time.perf_counter()\n"
        "    kp_ot, des_ot = orb_test.detectAndCompute(img_t, None)\n"
        "    orb_good = 0\n"
        "    if des_ot is not None and len(des_ot) >= 2:\n"
        "        pairs = bf_orb.knnMatch(des_o0, des_ot, k=2)\n"
        "        orb_good = sum(1 for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance)\n"
        "    orb_ms = (time.perf_counter() - t0) * 1000.0\n\n"
        "    t1 = time.perf_counter()\n"
        "    kp_st, des_st = sift_test.detectAndCompute(img_t, None)\n"
        "    sift_good = 0\n"
        "    if des_st is not None and len(des_st) >= 2:\n"
        "        pairs_s = bf_sift.knnMatch(des_s0, des_st, k=2)\n"
        "        sift_good = sum(1 for p in pairs_s if len(p) == 2 and p[0].distance < 0.75 * p[1].distance)\n"
        "    sift_ms = (time.perf_counter() - t1) * 1000.0\n\n"
        "    results.append((label, orb_good, orb_ms, sift_good, sift_ms))\n"
        "    print(f'{label:<20} | {orb_good:>8d} | {orb_ms:>8.2f} | {sift_good:>9d} | {sift_ms:>8.2f}')\n\n"
        "# Plot ORB vs SIFT robustness bar chart\n"
        "labels = [r[0] for r in results]\n"
        "orb_counts = [r[1] for r in results]\n"
        "sift_counts = [r[3] for r in results]\n"
        "x_idx = np.arange(len(labels))\n"
        "width = 0.36\n\n"
        "fig, ax = plt.subplots(figsize=(12, 6))\n"
        "b1 = ax.bar(x_idx - width / 2, orb_counts, width, label='ORB (256-bit Binary)', color='#2563eb')\n"
        "b2 = ax.bar(x_idx + width / 2, sift_counts, width, label='SIFT (128-D Float)', color='#f59e0b')\n"
        "ax.bar_label(b1, padding=3, fontsize=10)\n"
        "ax.bar_label(b2, padding=3, fontsize=10)\n"
        "ax.set_ylabel('Good Matches (Lowe\\'s Ratio < 0.75)', fontsize=11)\n"
        "ax.set_title('Robustness Stress-Test: ORB vs SIFT on cat.jpg Transformations', fontsize=13, fontweight='bold')\n"
        "ax.set_xticks(x_idx)\n"
        "ax.set_xticklabels(labels, rotation=15, ha='right')\n"
        "ax.legend()\n"
        "ax.grid(axis='y', linestyle='--', alpha=0.4)\n"
        "plt.tight_layout()\n"
        "fig.savefig('outputs/robustness_chart.png', dpi=150, bbox_inches='tight')\n"
        "plt.show()"
    ))

    # Cell 11: Step 6 Reflection & Discussion
    cells.append(nbf.v4.new_markdown_cell(reflection_md))

    nb["cells"] = cells
    return nb


def save_and_execute(nb: nbf.NotebookNode, proj_dir: str, nb_name: str = "Digital_Detective_Lab_Cat.ipynb") -> None:
    nb_path = os.path.join(proj_dir, nb_name)
    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    client = NotebookClient(
        nb,
        timeout=120,
        kernel_name="python3",
        resources={"metadata": {"path": proj_dir}},
    )
    client.execute()

    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    errors = []
    for idx, cell in enumerate(nb.cells):
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                errors.append((idx, out.get("ename"), out.get("evalue")))
            elif out.get("output_type") == "stream" and out.get("name") == "stdout":
                print(f"=== Cell {idx} stdout ===")
                print(out.get("text", "").strip())
    if errors:
        raise RuntimeError(f"Notebook errors: {errors}")
    print("\nNotebook executed cleanly with 0 errors!")


if __name__ == "__main__":
    proj_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    nb = build_notebook()
    save_and_execute(nb, proj_dir)
