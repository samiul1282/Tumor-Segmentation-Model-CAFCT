import cv2
import numpy as np
from skimage import io
import matplotlib.pyplot as plt
from scipy.ndimage import shift as nd_shift

# ==================== STEP 1: LOAD AND PREPROCESS ====================

def load_and_prepare_images(drone_path, chm_path):
    """Load images, ensure same dimensions, and handle multi-channel issues"""
    # Load drone image (force grayscale)
    drone = io.imread(drone_path, as_gray=True)
    
    # Load CHM image
    chm = io.imread(chm_path)
    # Handle potential multi-channel CHM (take first band)
    if chm.ndim == 3:
        chm = chm[:, :, 0]
    # Handle NaN values
    chm = np.nan_to_num(chm, nan=0)
    
    # Ensure both images have exactly the same dimensions
    h, w = drone.shape
    chm = cv2.resize(chm, (w, h), interpolation=cv2.INTER_NEAREST)
    
    print(f"Drone shape: {drone.shape}")
    print(f"CHM shape: {chm.shape}")
    
    return drone, chm

# Load your images
drone, chm = load_and_prepare_images('drone.png', 'chm.png')

# ==================== STEP 2: INTENTIONALLY MISALIGN CHM ====================

def misalign_image(image, shift_y, shift_x, rotation=0, scale=1.0):
    """Apply known misalignment to test the algorithm"""
    h, w = image.shape
    
    # Apply rotation and scaling first
    center = (w // 2, h // 2)
    M_rot_scale = cv2.getRotationMatrix2D(center, rotation, scale)
    misaligned = cv2.warpAffine(image, M_rot_scale, (w, h), 
                                borderMode=cv2.BORDER_CONSTANT, 
                                borderValue=0)
    
    # Apply translation
    M_translate = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    misaligned = cv2.warpAffine(misaligned, M_translate, (w, h),
                                borderMode=cv2.BORDER_CONSTANT,
                                borderValue=0)
    
    return misaligned, (shift_y, shift_x, rotation, scale)

# Apply known misalignment (e.g., shift down by 30px, right by 25px)
chm_misaligned, true_params = misalign_image(chm, shift_y=30, shift_x=25, rotation=5, scale=1.02)

print(f"\nApplied misalignment:")
print(f"True shift (y, x): ({true_params[0]}, {true_params[1]})")
print(f"True rotation: {true_params[2]}°")
print(f"True scale: {true_params[3]}")

# ==================== STEP 3: GRADIENT CORRELATION ALGORITHM ====================

def compute_gradients(image):
    """Compute gradient magnitude and orientation"""
    # Ensure image is float64 for proper gradient calculation
    img_64 = image.astype(np.float64)
    
    grad_x = cv2.Sobel(img_64, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(img_64, cv2.CV_64F, 0, 1, ksize=3)
    
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)
    grad_orient = np.arctan2(grad_y, grad_x)
    
    # Create combined feature map
    feature = grad_mag * np.cos(grad_orient)
    
    # Normalize to uint8
    feature_norm = cv2.normalize(feature, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    return feature_norm, grad_mag, grad_orient

# Compute gradients for both images
drone_feature, grad_mag_drone, grad_orient_drone = compute_gradients(drone)
chm_feature, grad_mag_chm, grad_orient_chm = compute_gradients(chm_misaligned)

def gradient_correlation(fixed, moving):
    """Compute translation between gradient images using FFT"""
    # Ensure both images are same size
    assert fixed.shape == moving.shape, f"Shape mismatch: {fixed.shape} vs {moving.shape}"
    
    # Create window function (matching image dimensions exactly)
    h, w = fixed.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    
    fixed_win = fixed * window
    moving_win = moving * window
    
    # FFT and cross-power spectrum
    G_f = np.fft.fft2(fixed_win)
    G_m = np.fft.fft2(moving_win)
    
    # Phase correlation (add small epsilon to avoid division by zero)
    R = (G_f * G_m.conj()) / (np.abs(G_f * G_m.conj()) + 1e-10)
    r = np.fft.ifft2(R)
    
    # Find peak location
    max_idx = np.unravel_index(np.argmax(np.abs(r)), r.shape)
    
    # Convert to shift (center is 0,0)
    shift_y = max_idx[0] - h // 2
    shift_x = max_idx[1] - w // 2
    
    # Compute confidence (peak correlation value)
    confidence = np.max(np.abs(r))
    
    return (shift_y, shift_x), confidence, np.abs(r)

# Estimate translation
estimated_shift, confidence, correlation_map = gradient_correlation(drone_feature, chm_feature)

print(f"\nEstimated shift (y, x): {estimated_shift}")
print(f"True shift (y, x): ({true_params[0]}, {true_params[1]})")
print(f"Shift error: ({estimated_shift[0] - true_params[0]}, {estimated_shift[1] - true_params[1]})")
print(f"Confidence: {confidence:.3f}")

# ==================== STEP 4: APPLY CORRECTION AND VISUALIZE ====================

# Apply estimated translation to misaligned CHM
h, w = drone.shape
M_correct = np.float32([[1, 0, estimated_shift[1]], [0, 1, estimated_shift[0]]])
chm_corrected = cv2.warpAffine(chm_misaligned, M_correct, (w, h),
                               borderMode=cv2.BORDER_CONSTANT,
                               borderValue=0)

# ==================== STEP 5: COMPREHENSIVE VISUALIZATION ====================

fig = plt.figure(figsize=(16, 12))

# BEFORE ALIGNMENT
ax1 = plt.subplot(3, 4, 1)
ax1.imshow(drone, cmap='gray')
ax1.set_title('Drone Image (Reference)')
ax1.axis('off')

ax2 = plt.subplot(3, 4, 2)
ax2.imshow(chm, cmap='terrain')
ax2.set_title('Original CHM (Ground Truth)')
ax2.axis('off')

ax3 = plt.subplot(3, 4, 3)
ax3.imshow(chm_misaligned, cmap='terrain')
ax3.set_title(f'Misaligned CHM\n(shift: {true_params[0]}, {true_params[1]})')
ax3.axis('off')

ax4 = plt.subplot(3, 4, 4)
diff_before = np.abs(drone - chm_misaligned)
im = ax4.imshow(diff_before, cmap='hot')
ax4.set_title(f'Difference Before\n(Mean: {diff_before.mean():.3f})')
ax4.axis('off')
plt.colorbar(im, ax=ax4, fraction=0.046)

# GRADIENT FEATURES
ax5 = plt.subplot(3, 4, 5)
ax5.imshow(grad_mag_drone, cmap='hot')
ax5.set_title('Drone Gradient Magnitude')
ax5.axis('off')

ax6 = plt.subplot(3, 4, 6)
ax5.imshow(grad_orient_drone, cmap='hsv')
ax5.set_title('Drone Gradient Orientation')
ax5.axis('off')

ax7 = plt.subplot(3, 4, 7)
ax7.imshow(grad_mag_chm, cmap='hot')
ax7.set_title('Misaligned CHM Gradient Magnitude')
ax7.axis('off')

ax8 = plt.subplot(3, 4, 8)
ax8.imshow(grad_orient_chm, cmap='hsv')
ax8.set_title('Misaligned CHM Gradient Orientation')
ax8.axis('off')

# CORRELATION RESULTS
ax9 = plt.subplot(3, 4, 9)
ax9.imshow(correlation_map, cmap='viridis')
ax9.set_title('Correlation Map\n(Red = Peak)')
ax9.axis('off')
peak_y, peak_x = estimated_shift[0] + h//2, estimated_shift[1] + w//2
ax9.plot(peak_x, peak_y, 'ro', markersize=10)

# AFTER ALIGNMENT
ax10 = plt.subplot(3, 4, 10)
ax10.imshow(chm_corrected, cmap='terrain')
ax10.set_title('Corrected CHM')
ax10.axis('off')

ax11 = plt.subplot(3, 4, 11)
diff_after = np.abs(drone - chm_corrected)
im = ax11.imshow(diff_after, cmap='hot')
ax11.set_title(f'Difference After\n(Mean: {diff_after.mean():.3f})')
ax11.axis('off')
plt.colorbar(im, ax=ax11, fraction=0.046)

ax12 = plt.subplot(3, 4, 12)
improvement = diff_before - diff_after
im12 = ax12.imshow(improvement, cmap='RdYlGn')
ax12.set_title(f'Improvement\n(Positive = Better)')
ax12.axis('off')
plt.colorbar(im12, ax=ax12, fraction=0.046)

plt.tight_layout()
plt.suptitle(f'Gradient-Based Alignment Results\nEstimated Shift: {estimated_shift} | Confidence: {confidence:.3f}', 
             fontsize=16, y=0.995)
plt.show()

# Print summary
print(f"\n{'='*50}")
print("ALIGNMENT SUMMARY")
print(f"{'='*50}")
print(f"True misalignment: Y={true_params[0]:5.1f}, X={true_params[1]:5.1f}")
print(f"Estimated shift:   Y={estimated_shift[0]:5.1f}, X={estimated_shift[1]:5.1f}")
print(f"Error:            Y={estimated_shift[0]-true_params[0]:5.1f}, X={estimated_shift[1]-true_params[1]:5.1f}")
print(f"Confidence:        {confidence:.3f}")
print(f"Difference reduction: {((diff_before.mean() - diff_after.mean()) / diff_before.mean() * 100):.1f}%")
print(f"{'='*50}")