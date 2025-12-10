import cv2
import numpy as np
from skimage import io

# Load and preprocess
drone = io.imread('drone.png', as_gray=True)
chm = io.imread('chm.png')
chm = np.nan_to_num(chm, nan=0)

# Compute gradients for drone image
grad_x_drone = cv2.Sobel(drone, cv2.CV_64F, 1, 0, ksize=3)
grad_y_drone = cv2.Sobel(drone, cv2.CV_64F, 0, 1, ksize=3)
grad_mag_drone = np.sqrt(grad_x_drone**2 + grad_y_drone**2)
grad_orient_drone = np.arctan2(grad_y_drone, grad_x_drone)

# Compute gradients for CHM
grad_x_chm = cv2.Sobel(chm, cv2.CV_64F, 1, 0, ksize=3)
grad_y_chm = cv2.Sobel(chm, cv2.CV_64F, 0, 1, ksize=3)
grad_mag_chm = np.sqrt(grad_x_chm**2 + grad_y_chm**2)
grad_orient_chm = np.arctan2(grad_y_chm, grad_x_chm)

# Create combined feature map: magnitude * orientation consistency
# Weight by gradient strength
drone_feature = grad_mag_drone * np.cos(grad_orient_drone)
chm_feature = grad_mag_chm * np.cos(grad_orient_chm)

# Normalize
drone_feature = cv2.normalize(drone_feature, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
chm_feature = cv2.normalize(chm_feature, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

# FFT-based cross-correlation of gradient maps
def gradient_correlation(fixed, moving):
    """Compute translation between gradient images"""
    # Window functions to reduce edge effects
    window = np.outer(np.hanning(fixed.shape[0]), np.hanning(fixed.shape[1]))
    
    fixed_win = fixed * window
    moving_win = moving * window
    
    # FFT and cross-power spectrum
    G_f = np.fft.fft2(fixed_win)
    G_m = np.fft.fft2(moving_win)
    
    R = (G_f * G_m.conj()) / np.abs(G_f * G_m.conj())
    r = np.fft.ifft2(R)
    
    # Find peak
    max_idx = np.unravel_index(np.argmax(np.abs(r)), r.shape)
    shift = np.array(max_idx) - np.array(fixed.shape) // 2
    
    return shift, np.max(np.abs(r))

# Estimate translation
shift, confidence = gradient_correlation(drone_feature, chm_feature)
print(f"Detected shift (y, x): {shift}, Confidence: {confidence:.3f}")

# Apply translation
M_translate = np.float32([[1, 0, shift[1]], [0, 1, shift[0]]])
chm_aligned = cv2.warpAffine(chm, M_translate, (drone.shape[1], drone.shape[0]))

# Visualize gradients
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes[0,0].imshow(drone, cmap='gray')
axes[0,0].set_title('Drone Image')
axes[0,1].imshow(grad_mag_drone, cmap='hot')
axes[0,1].set_title('Drone Gradient Magnitude')
axes[0,2].imshow(grad_orient_drone, cmap='hsv')
axes[0,2].set_title('Drone Gradient Orientation')

axes[1,0].imshow(chm, cmap='terrain')
axes[1,0].set_title('CHM')
axes[1,1].imshow(grad_mag_chm, cmap='hot')
axes[1,1].set_title('CHM Gradient Magnitude')
axes[1,2].imshow(grad_orient_chm, cmap='hsv')
axes[1,2].set_title('CHM Gradient Orientation')
plt.tight_layout()
plt.show()