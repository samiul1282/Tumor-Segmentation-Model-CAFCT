import cv2
import numpy as np
import rasterio
from skimage.registration import phase_cross_correlation
from scipy.ndimage import shift as nd_shift
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# ==================== PHASE 1: LOAD & PREPROCESS ====================

def load_and_preprocess(drone_path, chm_path):
    """Load images with dimensional consistency checks"""
    with rasterio.open(drone_path) as src:
        # Load RGB and convert to grayscale
        drone_rgb = src.read([1, 2, 3])
        drone_gray = 0.299 * drone_rgb[0] + 0.587 * drone_rgb[1] + 0.114 * drone_rgb[2]
        drone_gray = drone_gray.astype(np.float32)
    
    with rasterio.open(chm_path) as src:
        chm = src.read(1).astype(np.float32)
        chm = np.where(chm == src.nodata, np.nan, chm)
        
    # Ensure identical dimensions (critical!)
    if drone_gray.shape != chm.shape:
        h, w = drone_gray.shape
        chm = cv2.resize(chm, (w, h), interpolation=cv2.INTER_CUBIC)
    
    # Fill CHM voids
    from scipy import ndimage
    chm_filled = ndimage.generic_filter(chm, np.nanmean, size=5, mode='constant', cval=np.nan)
    chm_filled = np.nan_to_num(chm_filled, nan=0)
    
    # Normalize to [0, 1]
    drone_norm = (drone_gray - drone_gray.min()) / (drone_gray.max() - drone_gray.min() + 1e-8)
    chm_norm = (chm_filled - chm_filled.min()) / (chm_filled.max() - chm_filled.min() + 1e-8)
    
    return drone_norm, chm_norm

# ==================== PHASE 2: MISALIGNMENT FUNCTION ====================

def apply_misalignment(image, shift_y, shift_x, rotation_deg=0, scale_factor=1.0):
    """
    Apply controlled misalignment to test the algorithm
    Returns misaligned image and true parameters
    """
    h, w = image.shape
    
    # Rotation and scaling around image center
    center = (w // 2, h // 2)
    M_rot_scale = cv2.getRotationMatrix2D(center, rotation_deg, scale_factor)
    
    # Apply rotation/scaling
    misaligned = cv2.warpAffine(image, M_rot_scale, (w, h), 
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    
    # Apply translation
    M_translate = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    misaligned = cv2.warpAffine(misaligned, M_translate, (w, h),
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    
    true_params = {'shift_y': shift_y, 'shift_x': shift_x, 
                   'rotation': rotation_deg, 'scale': scale_factor}
    
    return misaligned, true_params

# ==================== PHASE 3: CORE ALIGNMENT ALGORITHM ====================

def phase_correlation_alignment(fixed, moving, upsample_factor=100):
    """
    Enhanced phase correlation with confidence metrics
    """
    h, w = fixed.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    
    fixed_win = fixed * window
    moving_win = moving * window
    
    # Phase correlation
    shift, error, diffphase = phase_cross_correlation(
        fixed_win, moving_win, upsample_factor=upsample_factor, space='real'
    )
    
    # Compute correlation map and confidence
    G_f = np.fft.fft2(fixed_win)
    G_m = np.fft.fft2(moving_win)
    R = (G_f * G_m.conj()) / (np.abs(G_f * G_m.conj()) + 1e-10)
    correlation_map = np.fft.ifftshift(np.abs(np.fft.ifft2(R)))
    
    confidence = np.max(correlation_map)
    
    return shift, error, diffphase, confidence, correlation_map

# ==================== PHASE 4: EXECUTION & VALIDATION ====================

# Load relatively aligned images
drone_img, chm_img = load_and_preprocess('./sample/image (3).png', './sample/image (3).png')

# Apply known misalignment (example: shift +20, +15, rotate 3°, scale 1.01)
chm_misaligned, true_params = apply_misalignment(
    chm_img, shift_y=20, shift_x=15, rotation_deg=3, scale_factor=1.01
)

# Align misaligned CHM back to drone image
estimated_shift, error, diffphase, confidence, corr_map = phase_correlation_alignment(
    drone_img, chm_misaligned, upsample_factor=100
)

# Apply correction
chm_corrected = nd_shift(chm_misaligned, estimated_shift, mode='constant', cval=0)

# ==================== PHASE 5: COMPREHENSIVE VISUALIZATION ====================

fig = plt.figure(figsize=(18, 14))

# ROW 1: Original State
ax1 = plt.subplot(3, 4, 1)
ax1.imshow(drone_img, cmap='gray')
ax1.set_title('Drone Image\n(Reference)', fontsize=10, fontweight='bold')
ax1.axis('off')

ax2 = plt.subplot(3, 4, 2)
ax2.imshow(chm_img, cmap='terrain', vmin=0, vmax=1)
ax2.set_title('Original CHM\n(Aligned Ground Truth)', fontsize=10, fontweight='bold')
ax2.axis('off')

ax3 = plt.subplot(3, 4, 3)
ax3.imshow(chm_misaligned, cmap='terrain', vmin=0, vmax=1)
ax3.set_title(f'Misaligned CHM\n(Applied: Y={true_params["shift_y"]}, X={true_params["shift_x"]})', 
              fontsize=10, fontweight='bold')
ax3.axis('off')
# Add red border to highlight misalignment
rect = Rectangle((10, 10), drone_img.shape[1]-20, drone_img.shape[0]-20,
                linewidth=3, edgecolor='red', facecolor='none')
ax3.add_patch(rect)

ax4 = plt.subplot(3, 4, 4)
diff_before = np.abs(drone_img - chm_misaligned)
im4 = ax4.imshow(diff_before, cmap='hot')
ax4.set_title(f'Difference (Before)\nMean Error: {diff_before.mean():.4f}', 
              fontsize=10, fontweight='bold')
ax4.axis('off')
plt.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)

# ROW 2: Feature Extraction
ax5 = plt.subplot(3, 4, 5)
# Gradient magnitude for visualization
grad_drone = np.sqrt(cv2.Sobel(drone_img, cv2.CV_64F, 1, 0, ksize=3)**2 + 
                     cv2.Sobel(drone_img, cv2.CV_64F, 0, 1, ksize=3)**2)
ax5.imshow(grad_drone, cmap='magma')
ax5.set_title('Drone: Gradient Features', fontsize=10)
ax5.axis('off')

ax6 = plt.subplot(3, 4, 6)
grad_chm = np.sqrt(cv2.Sobel(chm_misaligned, cv2.CV_64F, 1, 0, ksize=3)**2 + 
                   cv2.Sobel(chm_misaligned, cv2.CV_64F, 0, 1, ksize=3)**2)
ax6.imshow(grad_chm, cmap='magma')
ax6.set_title('CHM: Gradient Features\n(Note slight offset)', fontsize=10)
ax6.axis('off')

ax7 = plt.subplot(3, 4, 7)
ax7.imshow(corr_map, cmap='viridis')
peak_y, peak_x = np.unravel_index(np.argmax(corr_map), corr_map.shape)
ax7.plot(peak_x, peak_y, 'ro', markersize=8, label='Detected Peak')
ax7.set_title(f'Phase Correlation Map\nConfidence: {confidence:.3f}', fontsize=10, fontweight='bold')
ax7.axis('off')
ax7.legend(loc='upper right', fontsize=8)

ax8 = plt.subplot(3, 4, 8)
# Cross-section through correlation peak
profile_y = corr_map[:, peak_x]
profile_x = corr_map[peak_y, :]
ax8.plot(profile_x, color='blue', label=f'X-profile at y={peak_y}', linewidth=2)
ax8.plot(profile_y, color='orange', label=f'Y-profile at x={peak_x}', linewidth=2)
ax8.axvline(x=peak_x, color='red', linestyle='--', alpha=0.5)
ax8.set_title('Correlation Profiles', fontsize=10)
ax8.legend(fontsize=8)
ax8.grid(True, alpha=0.3)

# ROW 3: Results & Validation
ax9 = plt.subplot(3, 4, 9)
ax9.imshow(chm_corrected, cmap='terrain', vmin=0, vmax=1)
ax9.set_title('Corrected CHM\n(Phase Correlation Result)', fontsize=10, fontweight='bold')
ax9.axis('off')

ax10 = plt.subplot(3, 4, 10)
diff_after = np.abs(drone_img - chm_corrected)
im10 = ax10.imshow(diff_after, cmap='hot')
ax10.set_title(f'Difference (After)\nMean Error: {diff_after.mean():.4f}', 
               fontsize=10, fontweight='bold')
ax10.axis('off')
plt.colorbar(im10, ax=ax10, fraction=0.046, pad=0.04)

ax11 = plt.subplot(3, 4, 11)
improvement = diff_before - diff_after
im11 = ax11.imshow(improvement, cmap='RdYlGn', vmin=-0.1, vmax=0.1)
ax11.set_title(f'Improvement Map\n(Red=Better, Blue=Worse)', fontsize=10)
ax11.axis('off')
plt.colorbar(im11, ax=ax11, fraction=0.046, pad=0.04)

ax12 = plt.subplot(3, 4, 12)
ax12.axis('off')  # Space for metrics text
ax12.text(0.05, 0.95, "ALIGNMENT METRICS", fontsize=12, fontweight='bold', 
          transform=ax12.transAxes, verticalalignment='top')
metrics_text = f"""
True Misalignment:
  Y-shift: {true_params['shift_y']:6.2f} px
  X-shift: {true_params['shift_x']:6.2f} px
  Rotation: {true_params['rotation']:5.2f}°
  Scale: {true_params['scale']:7.4f}

Estimated Shift:
  Y-shift: {estimated_shift[0]:6.2f} px
  X-shift: {estimated_shift[1]:6.2f} px

Error (Est. - True):
  Y-error: {estimated_shift[0]-true_params['shift_y']:6.2f} px
  X-error: {estimated_shift[1]-true_params['shift_x']:6.2f} px

Validation:
  Confidence: {confidence:8.3f}
  Error Reduction: {((diff_before.mean() - diff_after.mean()) / diff_before.mean() * 100):5.1f}%
"""
ax12.text(0.05, 0.70, metrics_text, fontsize=10, family='monospace',
          transform=ax12.transAxes, verticalalignment='top')

plt.tight_layout()
plt.subplots_adjust(top=0.94)
# plt.suptitle('Phase Correlation Alignment: Complete Workflow\n' + 
#              f'Misalignment → Detection → Correction → Validation', 
#              fontsize=14, fontweight='bold')
plt.show()

# ==================== SUMMARY OUTPUT ====================

print("\n" + "="*60)
print("PHASE CORRELATION ALIGNMENT SUMMARY")
print("="*60)
print(f"Applied Misalignment: Y={true_params['shift_y']:5.1f}, X={true_params['shift_x']:5.1f}")
print(f"Estimated Correction: Y={estimated_shift[0]:5.1f}, X={estimated_shift[1]:5.1f}")
print(f"Alignment Error: ΔY={estimated_shift[0]-true_params['shift_y']:6.2f}, ΔX={estimated_shift[1]-true_params['shift_x']:6.2f}")
print(f"Confidence Score: {confidence:.3f}")
print(f"Mean Difference Before: {diff_before.mean():.4f}")
print(f"Mean Difference After: {diff_after.mean():.4f}")
print(f"Improvement: {((diff_before.mean() - diff_after.mean()) / diff_before.mean() * 100):.1f}%")
print("="*60)