"""Build the correlated cluttered scene (messy_cat.jpg) from cat.jpg and outputs/room_bg.jpg."""

import os
import cv2
import numpy as np


def segment_cat(cat_bgr: np.ndarray) -> np.ndarray:
    """Segment the cat from cat.jpg using GrabCut while excluding backdrop & watermark."""
    h, w = cat_bgr.shape[:2]
    mask = np.full((h, w), cv2.GC_BGD, dtype=np.uint8)

    # Tight elliptical/polygonal probable-foreground envelope around the cat
    # Head + body + tail silhouette
    cv2.ellipse(mask, center=(325, 118), axes=(88, 74), angle=0, startAngle=0, endAngle=360, color=cv2.GC_PR_FGD, thickness=-1)
    cv2.ellipse(mask, center=(322, 275), axes=(132, 145), angle=0, startAngle=0, endAngle=360, color=cv2.GC_PR_FGD, thickness=-1)
    cv2.ellipse(mask, center=(445, 365), axes=(105, 62), angle=10, startAngle=0, endAngle=360, color=cv2.GC_PR_FGD, thickness=-1)

    # Definite foreground core (face, white chest, front paws, brown tail core)
    cv2.ellipse(mask, center=(325, 120), axes=(52, 46), angle=0, startAngle=0, endAngle=360, color=cv2.GC_FGD, thickness=-1)
    cv2.ellipse(mask, center=(308, 285), axes=(68, 110), angle=0, startAngle=0, endAngle=360, color=cv2.GC_FGD, thickness=-1)
    cv2.ellipse(mask, center=(435, 368), axes=(65, 32), angle=8, startAngle=0, endAngle=360, color=cv2.GC_FGD, thickness=-1)

    # Explicitly mark outer background and bottom-left watermark as definite background
    mask[:42, :] = cv2.GC_BGD
    mask[h - 22 :, :] = cv2.GC_BGD
    mask[:, :175] = cv2.GC_BGD
    mask[:, w - 115 :] = cv2.GC_BGD
    mask[380:445, 130:230] = cv2.GC_BGD

    # Dark studio backdrop pixels outside the bright fur core -> probable/definite background
    gray = cv2.cvtColor(cat_bgr, cv2.COLOR_BGR2GRAY)
    dark_wall = (gray < 58) & (np.arange(h)[:, None] < 365)
    mask[dark_wall & (mask != cv2.GC_FGD)] = cv2.GC_BGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(cat_bgr, mask, None, bgd_model, fgd_model, 8, cv2.GC_INIT_WITH_MASK)

    fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    # Keep only largest connected component to drop stray specks
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    if num_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg_mask = np.where(labels == largest, 255, 0).astype(np.uint8)

    # Smooth edges: slight erosion to remove dark fringe, morphological close for holes, then soft feather
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel_close)
    kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_mask = cv2.erode(fg_mask, kernel_erode, iterations=1)
    alpha = cv2.GaussianBlur(fg_mask.astype(np.float32) / 255.0, (5, 5), sigmaX=1.6)
    return np.clip(alpha, 0.0, 1.0)


def build_messy_scene(
    cat_path: str,
    bg_path: str,
    out_path: str,
    scale: float = 0.92,
    angle_deg: float = -6.0,
) -> dict:
    """Composite the segmented, transformed cat onto the cluttered tabletop background."""
    cat_bgr = cv2.imread(cat_path)
    bg_bgr = cv2.imread(bg_path)
    if cat_bgr is None or bg_bgr is None:
        raise FileNotFoundError("Could not read cat.jpg or background image.")

    bg_bgr = cv2.resize(bg_bgr, (1200, 800), interpolation=cv2.INTER_AREA)
    alpha = segment_cat(cat_bgr)

    # Subtle warm lighting shift to match the room scene
    cat_lit = cv2.convertScaleAbs(cat_bgr, alpha=1.03, beta=6)
    b, g, r = cv2.split(cat_lit)
    r = np.clip(r.astype(np.int16) + 5, 0, 255).astype(np.uint8)
    b = np.clip(b.astype(np.int16) - 4, 0, 255).astype(np.uint8)
    cat_lit = cv2.merge([b, g, r])

    # Crop tight around the segmented cat before scaling/rotating
    ys, xs = np.where(alpha > 0.05)
    y0, y1 = max(0, int(ys.min()) - 4), min(cat_bgr.shape[0], int(ys.max()) + 5)
    x0, x1 = max(0, int(xs.min()) - 4), min(cat_bgr.shape[1], int(xs.max()) + 5)
    cat_crop = cat_lit[y0:y1, x0:x1]
    alpha_crop = alpha[y0:y1, x0:x1]

    # Scale and rotate around center with expanded canvas
    new_w = int(cat_crop.shape[1] * scale)
    new_h = int(cat_crop.shape[0] * scale)
    cat_scaled = cv2.resize(cat_crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    alpha_scaled = cv2.resize(alpha_crop, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad = 60
    cw, ch = new_w + 2 * pad, new_h + 2 * pad
    M = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), angle_deg, 1.0)

    canvas_cat = np.zeros((ch, cw, 3), dtype=np.uint8)
    canvas_cat[pad : pad + new_h, pad : pad + new_w] = cat_scaled
    canvas_alpha = np.zeros((ch, cw), dtype=np.float32)
    canvas_alpha[pad : pad + new_h, pad : pad + new_w] = alpha_scaled

    cat_rot = cv2.warpAffine(canvas_cat, M, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    alpha_rot = cv2.warpAffine(canvas_alpha, M, (cw, ch), flags=cv2.INTER_LINEAR, borderValue=0.0)

    # Re-tighten crop after rotation
    rys, rxs = np.where(alpha_rot > 0.02)
    ry0, ry1 = int(rys.min()), int(rys.max()) + 1
    rx0, rx1 = int(rxs.min()), int(rxs.max()) + 1
    cat_rot = cat_rot[ry0:ry1, rx0:rx1]
    alpha_rot = alpha_rot[ry0:ry1, rx0:rx1]

    # Place cat on the center-right wooden tabletop
    fg_h, fg_w = cat_rot.shape[:2]
    paste_x = 785 - fg_w // 2
    paste_y = 755 - fg_h

    # Add soft elliptical contact shadow beneath paws/tail
    shadow = np.zeros((800, 1200), dtype=np.float32)
    cv2.ellipse(
        shadow,
        center=(paste_x + int(fg_w * 0.48), paste_y + fg_h - 14),
        axes=(int(fg_w * 0.44), 22),
        angle=0,
        startAngle=0,
        endAngle=360,
        color=0.48,
        thickness=-1,
    )
    shadow = cv2.GaussianBlur(shadow, (55, 27), sigmaX=20, sigmaY=9)
    scene = bg_bgr.astype(np.float32) * (1.0 - shadow[:, :, None])

    # Alpha-blend cat onto scene
    alpha_3 = alpha_rot[:, :, None]
    roi = scene[paste_y : paste_y + fg_h, paste_x : paste_x + fg_w]
    scene[paste_y : paste_y + fg_h, paste_x : paste_x + fg_w] = (
        cat_rot.astype(np.float32) * alpha_3 + roi * (1.0 - alpha_3)
    )
    scene_u8 = np.clip(scene, 0, 255).astype(np.uint8)
    cv2.imwrite(out_path, scene_u8, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # Quick ORB + Lowe's Ratio + RANSAC verification
    gray_cat = cv2.cvtColor(cat_bgr, cv2.COLOR_BGR2GRAY)
    gray_scene = cv2.cvtColor(scene_u8, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=500)
    kp1, des1 = orb.detectAndCompute(gray_cat, None)
    kp2, des2 = orb.detectAndCompute(gray_scene, None)

    bf_cc = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    raw_matches = bf_cc.match(des1, des2)

    bf_knn = cv2.BFMatcher(cv2.NORM_HAMMING)
    knn = bf_knn.knnMatch(des1, des2, k=2)
    good = [pair[0] for pair in knn if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]

    inliers = 0
    if len(good) >= 4:
        src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        _, hom_mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if hom_mask is not None:
            inliers = int(hom_mask.ravel().sum())

    return {
        "cat_shape": cat_bgr.shape,
        "scene_shape": scene_u8.shape,
        "kp_cat": len(kp1),
        "kp_scene": len(kp2),
        "raw_bf_matches": len(raw_matches),
        "ratio_good_matches": len(good),
        "ransac_inliers": inliers,
    }


if __name__ == "__main__":
    proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    stats = build_messy_scene(
        os.path.join(proj, "cat.jpg"),
        os.path.join(proj, "outputs", "room_bg.jpg"),
        os.path.join(proj, "messy_cat.jpg"),
    )
    print(stats)
