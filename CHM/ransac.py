import cv2
import numpy as np
import matplotlib.pyplot as plt
import json
from typing import Tuple

# -----------------------
# Utility functions
# -----------------------

def prepare_gray(img: np.ndarray) -> np.ndarray:
    """Return single-channel float32 image in [0,1]."""
    if img is None:
        raise ValueError("Input image is None")
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    gray = gray.astype(np.float32)
    if gray.max() > 1.0:
        gray /= 255.0
    return gray

def compose_affine(T_new: np.ndarray, T_prev: np.ndarray) -> np.ndarray:
    """Compose two 2x3 affine matrices: result = T_new ∘ T_prev"""
    A = np.vstack([T_new, [0.0, 0.0, 1.0]])
    B = np.vstack([T_prev, [0.0, 0.0, 1.0]])
    C = A @ B
    return C[:2, :].astype(np.float32)

def apply_affine(img: np.ndarray, M: np.ndarray, dsize: Tuple[int,int]) -> np.ndarray:
    """Warp image with 2x3 affine M safely."""
    flags = cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
    # OpenCV warpAffine applies src->dst using M, but since we want transform maps from dst to src
    # we pass WARP_INVERSE_MAP only if M maps dst->src. Here M maps src->dst so don't use INVERSE_MAP.
    return cv2.warpAffine(img, M, dsize, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

def create_overlay(drone: np.ndarray, chm: np.ndarray, alpha: float=0.6) -> np.ndarray:
    """Simple color overlay (drone in RGB vs chm as heatmap in red)."""
    # Ensure same size
    if drone.shape[:2] != chm.shape[:2]:
        chm = cv2.resize(chm, (drone.shape[1], drone.shape[0]))
    # make CHM 3-channel grayscale -> color
    if chm.ndim == 2:
        chm_color = cv2.applyColorMap((chm*255).astype(np.uint8), cv2.COLORMAP_JET)
    else:
        chm_color = chm.copy()
    drone_f = drone.astype(np.float32) / 255.0
    chm_f = chm_color.astype(np.float32) / 255.0
    overlay = (drone_f * (1-alpha) + chm_f * alpha)
    overlay = (overlay * 255).astype(np.uint8)
    return overlay

def evaluate_alignment(ref: np.ndarray, aligned: np.ndarray) -> dict:
    """Simple metrics: correlation^2 (MI-ish), NCC, mean absolute diff (SAD)"""
    r = prepare_gray(ref)
    a = prepare_gray(aligned)
    if r.shape != a.shape:
        a = cv2.resize(a, (r.shape[1], r.shape[0]))
    f1 = r.flatten()
    f2 = a.flatten()
    corr = np.corrcoef(f1, f2)[0,1]
    mi_like = float(corr**2)
    # NCC via matchTemplate requires same size
    try:
        ncc = float(cv2.matchTemplate((r*255).astype(np.uint8), (a*255).astype(np.uint8), cv2.TM_CCOEFF_NORMED)[0,0])
    except Exception:
        ncc = float(corr)  # fallback
    sad = float(np.mean(np.abs(r - a)))
    return {"MI": mi_like, "NCC": ncc, "SAD": sad}

# -----------------------
# Core registration steps
# -----------------------

def sift_ransac_affine(drone_img: np.ndarray, chm_img: np.ndarray,
                       min_matches: int = 8) -> Tuple[np.ndarray, np.ndarray, list]:
    """
    Detect SIFT, match with FLANN, then robustly estimate an AFFINE with RANSAC.
    Returns:
      - affine_2x3 (numpy float32)
      - visualization image (drawMatches)
      - keypoints/matches info (for debug)
    """
    # Prepare grayscale images scaled to uint8 for SIFT
    drone_gray = prepare_gray(drone_img)
    chm_gray = prepare_gray(chm_img)
    # scale to 0-255 uint8 for SIFT
    drone_u8 = (drone_gray * 255).astype(np.uint8)
    chm_u8 = (chm_gray * 255).astype(np.uint8)

    # Create SIFT detector (requires opencv-contrib)
    sift = cv2.SIFT_create()

    kp1, des1 = sift.detectAndCompute(drone_u8, None)
    kp2, des2 = sift.detectAndCompute(chm_u8, None)

    if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
        raise RuntimeError("Not enough SIFT keypoints found in one of the images.")

    # FLANN matcher params for SIFT (float descriptors)
    FLANN_INDEX_KDTREE = 1
    index_params = {"algorithm": FLANN_INDEX_KDTREE, "trees": 5}
    search_params = {"checks": 50}
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    matches = flann.knnMatch(des1, des2, k=2)
    # Ratio test
    good = []
    for m_n in matches:
        if len(m_n) != 2:
            continue
        m, n = m_n
        if m.distance < 0.75 * n.distance:
            good.append(m)

    if len(good) < min_matches:
        raise RuntimeError(f"Not enough good matches for RANSAC ({len(good)} found). Need >= {min_matches}")

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])

    # Estimate affine with RANSAC (robust to outliers)
    # returns 2x3 affine and mask of inliers
    affine_2x3, inliers = cv2.estimateAffine2D(pts2, pts1, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=2000, confidence=0.99)

    if affine_2x3 is None:
        raise RuntimeError("RANSAC failed to compute an affine transform.")

    # Visualization: draw matches (inliers highlighted)
    matches_img = cv2.drawMatches(drone_u8, kp1, chm_u8, kp2, good, None,
                                  matchColor=(0,255,0), singlePointColor=(255,0,0),
                                  matchesMask=inliers.ravel().tolist() if inliers is not None else None,
                                  flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    return affine_2x3.astype(np.float32), matches_img, [{"kp1": kp1, "kp2": kp2, "good_matches": good, "inliers": inliers}]

def ecc_refine_affine(ref_img: np.ndarray, mov_img: np.ndarray, init_affine: np.ndarray,
                      motion_type=cv2.MOTION_AFFINE, max_iter=1000, eps=1e-7) -> Tuple[np.ndarray, bool]:
    """
    Refine initial affine (2x3) using ECC. Returns refined 2x3 and success flag.
    - ref_img, mov_img should be grayscale float32 in [0,1].
    - init_affine is 2x3 mapping mov -> ref (so warping mov using init_affine)
    """
    ref = prepare_gray(ref_img).astype(np.float32)
    mov = prepare_gray(mov_img).astype(np.float32)
    # Resize mov to ref if sizes differ (ECC requires same shape)
    if ref.shape != mov.shape:
        mov = cv2.resize(mov, (ref.shape[1], ref.shape[0]))
    # ECC expects inputs in single channel float32 in range [0,1]
    # Convert init_affine to 2x3 float32
    warp = init_affine.copy().astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iter, eps)
    try:
        cc, warp_refined = cv2.findTransformECC(ref, mov, warp, motion_type, criteria, None, 1)
        if np.isnan(warp_refined).any():
            raise ValueError("ECC produced NaN values")
        return warp_refined.astype(np.float32), True
    except Exception as e:
        print("ECC refinement failed:", e)
        return init_affine.astype(np.float32), False

# -----------------------
# Main driver
# -----------------------

def register_sift_ransac_ecc(drone_path: str, chm_path: str,
                             out_aligned_chm: str = "aligned_chm.png",
                             out_overlay: str = "overlay.png",
                             visualize: bool = True):
    # Load images
    drone = cv2.imread(drone_path, cv2.IMREAD_COLOR)
    if drone is None:
        raise FileNotFoundError(f"Drone image not found: {drone_path}")
    chm = cv2.imread(chm_path, cv2.IMREAD_UNCHANGED)
    if chm is None:
        raise FileNotFoundError(f"CHM image not found: {chm_path}")

    # If CHM is multi-channel or high-bit, turn into normalized single channel for processing
    if chm.ndim == 3:
        chm_gray = cv2.cvtColor(chm, cv2.COLOR_BGR2GRAY)
    else:
        chm_gray = chm.copy()

    # Normalize chm to 0..1 float for processing and produce a uint8 visualization copy
    chm_min, chm_max = float(np.min(chm_gray)), float(np.max(chm_gray))
    if chm_max - chm_min == 0:
        raise ValueError("CHM image has zero dynamic range")
    chm_norm = (chm_gray - chm_min) / (chm_max - chm_min)
    chm_vis_u8 = (chm_norm * 255).astype(np.uint8)

    # Resize CHM to drone size if needed (we want to align pixel-grid)
    if drone.shape[:2] != chm_vis_u8.shape[:2]:
        chm_vis_u8 = cv2.resize(chm_vis_u8, (drone.shape[1], drone.shape[0]), interpolation=cv2.INTER_LINEAR)
        chm_norm = cv2.resize(chm_norm, (drone.shape[1], drone.shape[0]), interpolation=cv2.INTER_LINEAR)

    print("Running SIFT + RANSAC affine estimation...")
    affine_init, matches_img, meta = sift_ransac_affine(drone, chm_vis_u8, min_matches=8)
    print("Initial affine (2x3) from RANSAC:\n", affine_init)

    # Apply initial affine to CHM visualization & normalized
    height, width = drone.shape[:2]
    chm_warped_init_vis = cv2.warpAffine(chm_vis_u8, affine_init, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    chm_warped_init_norm = cv2.warpAffine((chm_norm*255).astype(np.uint8), affine_init, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    chm_warped_init_norm = chm_warped_init_norm.astype(np.float32) / 255.0

    # Evaluate initial alignment
    metrics_init = evaluate_alignment(drone, chm_warped_init_norm)
    print("Metrics after RANSAC init:", metrics_init)

    print("Running ECC refinement (this may take a few seconds)...")
    # ECC refines the mapping from MOV->REF. Our affine maps chm->drone (we estimated pts2->pts1)
    # For ECC, pass ref=drone gray, mov=chm_norm, and initial affine mapping mov->ref (affine_init).
    refined_affine, ecc_success = ecc_refine_affine(drone, chm_norm, affine_init)
    print("ECC success:", ecc_success)
    print("Refined affine (2x3):\n", refined_affine)

    # Compose final affine (refined ∘ init?) -> Actually refined already refines initial mapping; use refined directly.
    final_affine = refined_affine.astype(np.float32)

    # Warp CHM normalized using final affine
    chm_aligned_norm = cv2.warpAffine((chm_norm*255).astype(np.uint8), final_affine, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    chm_aligned_norm = chm_aligned_norm.astype(np.float32) / 255.0
    chm_aligned_vis = (chm_aligned_norm * 255).astype(np.uint8)

    # Save results
    cv2.imwrite(out_aligned_chm, chm_aligned_vis)
    overlay = create_overlay(drone, chm_aligned_vis, alpha=0.6)
    cv2.imwrite(out_overlay, overlay)

    metrics_final = evaluate_alignment(drone, chm_aligned_norm)
    print("Final metrics after ECC refinement:", metrics_final)

    # Optional visualize
    if visualize:
        fig, axes = plt.subplots(2,2,figsize=(12,10))
        axes[0,0].imshow(cv2.cvtColor(drone, cv2.COLOR_BGR2RGB))
        axes[0,0].set_title("Drone (Reference)"); axes[0,0].axis('off')

        axes[0,1].imshow(chm_vis_u8, cmap='gray')
        axes[0,1].set_title("CHM (Original resized)"); axes[0,1].axis('off')

        axes[1,0].imshow(cv2.cvtColor(matches_img, cv2.COLOR_BGR2RGB))
        axes[1,0].set_title("SIFT Matches (green=inliers)"); axes[1,0].axis('off')

        axes[1,1].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        axes[1,1].set_title("Overlay (Final)"); axes[1,1].axis('off')

        plt.tight_layout()
        plt.show()

    # Return useful info
    return {
        "affine_init": affine_init.tolist(),
        "refined_affine": final_affine.tolist(),
        "metrics_init": metrics_init,
        "metrics_final": metrics_final,
        "ecc_success": bool(ecc_success)
    }

# -----------------------
# Example usage
# -----------------------
if __name__ == "__main__":
    # Replace these paths with your files
    drone_path = "./sample/image (3).png"
    chm_path = "./sample/image (2).png"

    try:
        info = register_sift_ransac_ecc(drone_path, chm_path,
                                        out_aligned_chm="aligned_chm_sift_ransac_ecc.png",
                                        out_overlay="overlay_sift_ransac_ecc.png",
                                        visualize=True)
        print("\nRegistration info:")
        print(json.dumps(info, indent=2))
    except Exception as e:
        print("ERROR during registration:", e)
