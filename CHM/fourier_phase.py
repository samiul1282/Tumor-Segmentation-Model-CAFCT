import cv2
import numpy as np
import matplotlib.pyplot as plt

# --------------------------
# Utilities
# --------------------------

def prepare_gray(img):
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img.astype(np.float32)
    if img.max() > 1:
        img /= 255.
    return img


def phase_correlation_shift(img1, img2):
    """
    Estimate pure translation using Fourier Phase Correlation.
    """
    img1 = prepare_gray(img1)
    img2 = prepare_gray(img2)

    # window helps accuracy
    h, w = img1.shape
    hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
    img1 *= hann
    img2 *= hann

    shift, response = cv2.phaseCorrelate(img1, img2)
    dx, dy = shift   # shift from img2 → img1
    return dx, dy, response


def rotation_scale_from_logpolar(img1, img2):
    """
    Estimate rotation & scale using Log-Polar Fourier Phase Correlation.
    """
    img1 = prepare_gray(img1)
    img2 = prepare_gray(img2)

    # Fourier magnitude
    f1 = np.fft.fftshift(np.fft.fft2(img1))
    f2 = np.fft.fftshift(np.fft.fft2(img2))
    m1 = np.log(np.abs(f1) + 1)
    m2 = np.log(np.abs(f2) + 1)

    # Log-polar transform parameters
    center = (img1.shape[1]//2, img1.shape[0]//2)
    M = img1.shape[0]  # output radial size

    logpolar1 = cv2.warpPolar(m1, (M, M), center, M/np.log(M), cv2.WARP_POLAR_LOG)
    logpolar2 = cv2.warpPolar(m2, (M, M), center, M/np.log(M), cv2.WARP_POLAR_LOG)

    # Phase correlation in log-polar space
    (shiftX, shiftY), _ = cv2.phaseCorrelate(logpolar1, logpolar2)

    # Convert shift to rotation and scale
    rotation = 360 * shiftX / M
    scale = np.exp(shiftY / (M/np.log(M)))

    return rotation, scale


def affine_from_r_s_t(rotation_deg, scale, tx, ty, center):
    """
    Build affine matrix from rotation, scale, and translation.
    """
    theta = np.deg2rad(rotation_deg)

    # rotation + scale matrix
    R = np.array([
        [scale*np.cos(theta), -scale*np.sin(theta)],
        [scale*np.sin(theta),  scale*np.cos(theta)]
    ])

    # Full 2×3 affine
    M = np.zeros((2, 3), np.float32)
    M[:2, :2] = R

    # translations
    # IMPORTANT: account for rotation center
    c = np.array(center)
    M[:, 2] = np.array([tx, ty]) + c - R @ c

    return M


def apply_affine(img, M, shape):
    return cv2.warpAffine(img, M, (shape[1], shape[0]),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT)


# --------------------------
# Main registration pipeline
# --------------------------

def fourier_register(drone_path, chm_path):
    # Load images
    drone = cv2.imread(drone_path, cv2.IMREAD_COLOR)
    chm = cv2.imread(chm_path, cv2.IMREAD_UNCHANGED)

    # preprocess CHM
    if chm.ndim == 3:
        chm = cv2.cvtColor(chm, cv2.COLOR_BGR2GRAY)
    chm = prepare_gray(chm)

    # Resize CHM to drone for better spectral alignment
    chm = cv2.resize(chm, (drone.shape[1], drone.shape[0]))

    # ---- STEP 1: Rotation & Scale ----
    rot, scale = rotation_scale_from_logpolar(drone, chm)
    print("Estimated rotation:", rot)
    print("Estimated scale:", scale)

    # ---- STEP 2: Translation ----
    tx, ty, r = phase_correlation_shift(drone, chm)
    print("Estimated translation:", (tx, ty))

    # ---- STEP 3: Compose affine ----
    h, w = drone.shape[:2]
    center = (w//2, h//2)
    M = affine_from_r_s_t(rot, scale, tx, ty, center)
    print("Affine matrix:\n", M)

    # # ---- STEP 4: Warp CHM ----
    # aligned = apply_affine(chm, M, (h, w))

    # # ---- Visualization ----
    # overlay = cv2.addWeighted(prepare_gray(drone), 0.6, aligned, 0.4, 0)

    # plt.figure(figsize=(12,6))
    # plt.subplot(1,3,1); plt.imshow(drone[...,::-1]); plt.title("Drone")
    # plt.subplot(1,3,2); plt.imshow(chm, cmap='gray'); plt.title("CHM (normalized)")
    # plt.subplot(1,3,3); plt.imshow(overlay, cmap='inferno'); plt.title("Overlay")
    # plt.show()

    # ---- STEP 4: Warp CHM ----
    aligned = apply_affine(chm, M, (h, w))

    # Convert drone to grayscale for edge overlays
    drone_gray = prepare_gray(drone)

    # ------------------------------------------------------
    # 1. COLOR OVERLAY (CHM = RED, Drone = GREEN-BLUE)
    # ------------------------------------------------------
    drone_rgb = drone.astype(np.float32)
    drone_rgb /= drone_rgb.max()

    aligned_norm = aligned / (aligned.max() + 1e-6)

    # CHM only affects RED channel
    color_overlay = np.zeros_like(drone_rgb)
    color_overlay[..., 0] = aligned_norm      # CHM in red
    color_overlay[..., 1] = drone_rgb[..., 1] # keep drone G
    color_overlay[..., 2] = drone_rgb[..., 2] # keep drone B

    # ------------------------------------------------------
    # 2. EDGE OVERLAY (Canny edges)
    # ------------------------------------------------------
    drone_edges = cv2.Canny((drone_gray*255).astype(np.uint8), 80, 160)
    chm_edges = cv2.Canny((aligned*255).astype(np.uint8), 80, 160)

    edge_overlay = np.zeros((h, w, 3), np.uint8)
    edge_overlay[..., 1] = drone_edges        # drone edges = green
    edge_overlay[..., 2] = chm_edges          # CHM edges = red

    # ------------------------------------------------------
    # 3. CHECKERBOARD BLEND
    # ------------------------------------------------------
    patch = 50  # size of squares
    checkerboard = np.zeros((h, w), dtype=bool)

    for i in range(0, h, patch):
        for j in range(0, w, patch):
            if (i // patch + j // patch) % 2 == 0:
                checkerboard[i:i+patch, j:j+patch] = True

    checker = np.zeros_like(drone_gray)
    checker[checkerboard] = drone_gray[checkerboard]
    checker[~checkerboard] = aligned_norm[~checkerboard]

    # ------------------------------------------------------
    # SHOW ALL RESULTS
    # ------------------------------------------------------

    # #plt.subplot(2,2,3)
    # plt.figure
    # plt.imshow(color_overlay)
    # plt.savefig("color_overlay.png", dpi=300)
    # plt.title("Color Overlay (CHM=RED)")



    plt.figure(figsize=(16,10))

    plt.subplot(2,2,1)
    plt.imshow(drone[...,::-1])
    plt.title("Drone Image")

    plt.subplot(2,2,2)
    plt.imshow(aligned, cmap='gray')
    plt.title("CHM Aligned")

    plt.subplot(2,2,3)
    #plt.figure
    plt.imshow(color_overlay)
    #plt.savefig("color_overlay.png", dpi=300)
    plt.title("Color Overlay (CHM=RED)")

    plt.subplot(2,2,4)
    plt.imshow(edge_overlay)
    plt.title("Edge Overlay (Drone=Green, CHM=Blue)")

    plt.figure(figsize=(8,8))
    plt.imshow(checker, cmap='gray')
    plt.title("Checkerboard Alignment View")
    plt.axis('off')

    plt.show()


    return aligned, M


if __name__ == "__main__":
    # Example usage
    drone_image_path ='./sample/image (3).png'
    chm_image_path = './sample/image (2).png'
    aligned_chm, affine_matrix = fourier_register(drone_image_path, chm_image_path)