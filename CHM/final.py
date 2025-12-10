import cv2
import numpy as np
from typing import Tuple, List, Optional
import matplotlib.pyplot as plt
import os 


# =============================================================================
# 1. IMAGE SEPARATION STRATEGIES
# =============================================================================

def detect_overlap_type(image_path: str) -> str:
    """
    Auto-detect how images are overlapped in the PNG file.
    Returns: 'horizontal', 'vertical', 'channel', or 'alpha'
    """
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    # Check for alpha channel
    if img.ndim == 3 and img.shape[2] == 4:
        # Check if alpha is not all 255 (not just transparency)
        if not np.all(img[:,:,3] == 255):
            return 'alpha'
    
    # Check for channel-based separation (e.g., one image in R, another in G)
    if img.ndim == 3 and img.shape[2] >= 3:
        # If channels are nearly identical, it's likely a normal image
        # If very different, likely different images per channel
        channel_corr = []
        for i in range(3):
            for j in range(i+1, 3):
                corr = np.corrcoef(img[:,:,i].flatten(), img[:,:,j].flatten())[0,1]
                channel_corr.append(corr)
        
        # If channels are uncorrelated, likely different images
        if np.mean(channel_corr) < 0.5:
            return 'channel'
    
    # Check for side-by-side (horizontal split)
    h, w = img.shape[:2]
    left_half = img[:, :w//2]
    right_half = img[:, w//2:]
    
    # If halves are very different and not mostly black
    if not np.array_equal(left_half, right_half):
        if np.mean(left_half) > 10 and np.mean(right_half) > 10:
            return 'horizontal'
    
    # Check for vertical split
    top_half = img[:h//2, :]
    bottom_half = img[h//2:, :]
    
    if not np.array_equal(top_half, bottom_half):
        if np.mean(top_half) > 10 and np.mean(bottom_half) > 10:
            return 'vertical'
    
    raise ValueError("Could not detect overlap type. Image may be corrupted or uses custom format.")

def separate_images(img: np.ndarray, overlap_type: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Separate two images from a single overlapped image.
    Returns: (image1, image2)
    """
    if overlap_type == 'horizontal':
        w = img.shape[1]
        img1 = img[:, :w//2]
        img2 = img[:, w//2:]
        return img1, img2
    
    elif overlap_type == 'vertical':
        h = img.shape[0]
        img1 = img[:h//2, :]
        img2 = img[h//2:, :]
        return img1, img2
    
    elif overlap_type == 'channel':
        # Extract from first two channels
        img1 = img[:,:,0]  # First channel
        img2 = img[:,:,1]  # Second channel
        
        # Convert to 3-channel if needed
        if img1.ndim == 2:
            img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
        if img2.ndim == 2:
            img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
        
        return img1, img2
    
    elif overlap_type == 'alpha':
        # Assume img2 is in RGB, img1 is alpha channel
        rgb = img[:,:,:3]
        alpha = img[:,:,3]
        
        # Normalize alpha to 0-255 range
        if alpha.max() <= 1.0:
            alpha = (alpha * 255).astype(np.uint8)
        
        # Reconstruct overlay
        img1 = cv2.cvtColor(alpha, cv2.COLOR_GRAY2BGR)
        img2 = rgb
        
        return img1, img2
    
    else:
        raise ValueError(f"Unknown overlap type: {overlap_type}")

# =============================================================================
# 2. ADVANCED IMAGE ALIGNMENT (ECC ALGORITHM)
# =============================================================================

def align_images_ecc(
    img1: np.ndarray, 
    img2: np.ndarray, 
    motion_type: int = cv2.MOTION_AFFINE,
    max_iterations: int = 5000,
    termination_eps: float = 1e-8
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Align img2 to img1 using Enhanced Correlation Coefficient (ECC) algorithm.
    Works well for multi-modal images (e.g., RGB + CHM).
    
    Args:
        img1: Reference image (to align to)
        img2: Image to be aligned
        motion_type: cv2.MOTION_AFFINE, MOTION_EUCLIDEAN, MOTION_TRANSLATION, etc.
    
    Returns:
        (aligned_img2, warp_matrix)
    """
    # Convert to grayscale for alignment
    if len(img1.shape) > 2:
        img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    else:
        img1_gray = img1
    
    if len(img2.shape) > 2:
        img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    else:
        img2_gray = img2
    
    # Ensure same size
    if img1_gray.shape != img2_gray.shape:
        img2_gray = cv2.resize(img2_gray, (img1_gray.shape[1], img1_gray.shape[0]))
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    
    # Initialize warp matrix
    warp_matrix = np.eye(2, 3, dtype=np.float32)
    
    # Define termination criteria
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 
                max_iterations, termination_eps)
    
    try:
        # Run ECC algorithm
        (cc, warp_matrix) = cv2.findTransformECC(
            img1_gray, img2_gray, warp_matrix, motion_type, criteria
        )
        
        # Apply warp
        aligned_img2 = cv2.warpAffine(
            img2, warp_matrix, (img1.shape[1], img1.shape[0]),
            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )
        
        return aligned_img2, warp_matrix
        
    except Exception as e:
        print(f"ECC alignment failed: {e}. Returning unaligned image.")
        return img2, np.eye(2, 3, dtype=np.float32)

def feature_based_alignment(
    img1: np.ndarray, 
    img2: np.ndarray, 
    method: str = 'orb'
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Alternative alignment using feature matching (ORB/SIFT).
    Faster but less accurate for multi-modal images.
    """
    # Convert to grayscale
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY) if len(img1.shape) > 2 else img1
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY) if len(img2.shape) > 2 else img2
    
    # Detect features
    if method == 'orb':
        detector = cv2.ORB_create(5000)
    elif method == 'sift':
        detector = cv2.SIFT_create()
    else:
        raise ValueError("Method must be 'orb' or 'sift'")
    
    kp1, des1 = detector.detectAndCompute(gray1, None)
    kp2, des2 = detector.detectAndCompute(gray2, None)
    
    # Match features
    matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    matches = matcher.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)[:50]
    
    if len(matches) < 4:
        print("Not enough matches found. Returning unaligned image.")
        return img2, None
    
    # Extract points
    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    
    # Find homography
    M, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
    
    # Warp img2
    aligned_img2 = cv2.warpPerspective(img2, M, (img1.shape[1], img1.shape[0]))
    
    return aligned_img2, M

# =============================================================================
# 3. RECOMBINE IMAGES
# =============================================================================

def recombine_images(
    img1: np.ndarray, 
    img2: np.ndarray, 
    overlap_type: str,
    alpha: float = 0.5
) -> np.ndarray:
    """
    Recombine two aligned images back into a single overlapped image.
    """
    if overlap_type == 'horizontal':
        return np.hstack((img1, img2))
    
    elif overlap_type == 'vertical':
        return np.vstack((img1, img2))
    
    elif overlap_type == 'channel':
        # Stack in first two channels
        out = np.zeros((img1.shape[0], img1.shape[1], 3), dtype=img1.dtype)
        out[:,:,0] = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY) if img1.ndim == 3 else img1
        out[:,:,1] = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY) if img2.ndim == 3 else img2
        return out
    
    elif overlap_type == 'alpha':
        # Alpha blend
        if img1.ndim == 2:
            img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
        if img2.ndim == 3:
            img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
            img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
        
        # Create overlay
        overlay = cv2.addWeighted(img1, 1-alpha, img2, alpha, 0)
        # Add alpha channel
        alpha_channel = np.ones(img1.shape[:2], dtype=np.uint8) * int(alpha * 255)
        return cv2.merge([overlay, alpha_channel])
    
    else:
        raise ValueError(f"Unknown overlap type: {overlap_type}")

# =============================================================================
# 4. MAIN PROCESSING PIPELINE
# =============================================================================

def process_overlapped_png(
    input_path: str,
    output_path: str,
    alignment_method: str = 'ecc',
    motion_type: int = cv2.MOTION_AFFINE,
    visualize: bool = False
) -> bool:
    """
    Full pipeline: separate -> align -> recombine.
    
    Args:
        input_path: Path to input overlapped PNG
        output_path: Path to save aligned overlapped PNG
        alignment_method: 'ecc' or 'orb'
        motion_type: For ECC algorithm
        visualize: Show intermediate results
    """
    try:
        # Load image
        img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Could not load {input_path}")
        
        print(f"Processing: {input_path} | Shape: {img.shape}")
        
        # Detect overlap type
        overlap_type = detect_overlap_type(input_path)
        print(f"Detected overlap type: {overlap_type}")
        
        # Separate images
        img1, img2 = separate_images(img, overlap_type)
        print(f"Separated: img1={img1.shape}, img2={img2.shape}")
        
        if visualize:
            plt.figure(figsize=(12, 5))
            plt.subplot(1,2,1); plt.imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)); plt.title('Image 1 (Reference)')
            plt.subplot(1,2,2); plt.imshow(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)); plt.title('Image 2 (To Align)')
            plt.show()

        # Separate images
        img1, img2 = separate_images(img, overlap_type="vertical")
        print(f"Separated: img1={img1.shape}, img2={img2.shape}")
        
        if visualize:
            plt.figure(figsize=(12, 5))
            plt.subplot(1,2,1); plt.imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)); plt.title('Image 1 (Reference)')
            plt.subplot(1,2,2); plt.imshow(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)); plt.title('Image 2 (To Align)')
            plt.show()

        # Separate images
        img1, img2 = separate_images(img, overlap_type="channel")
        print(f"Separated: img1={img1.shape}, img2={img2.shape}")
        
        if visualize:
            plt.figure(figsize=(12, 5))
            plt.subplot(1,2,1); plt.imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)); plt.title('Image 1 (Reference)')
            plt.subplot(1,2,2); plt.imshow(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)); plt.title('Image 2 (To Align)')
            plt.show()

        # Separate images
        img1, img2 = separate_images(img, overlap_type="alpha")
        print(f"Separated: img1={img1.shape}, img2={img2.shape}")
        
        if visualize:
            plt.figure(figsize=(12, 5))
            plt.subplot(1,2,1); plt.imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)); plt.title('Image 1 (Reference)')
            plt.subplot(1,2,2); plt.imshow(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)); plt.title('Image 2 (To Align)')
            plt.show()


        
        
        # Align images
        print("Aligning images...")
        if alignment_method == 'ecc':
            aligned_img2, transform = align_images_ecc(img1, img2, motion_type)
        elif alignment_method == 'orb':
            aligned_img2, transform = feature_based_alignment(img1, img2, 'orb')
        else:
            raise ValueError("alignment_method must be 'ecc' or 'orb'")
        
        if visualize:
            plt.figure(figsize=(12, 5))
            plt.subplot(1,2,1); plt.imshow(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)); plt.title('Before Alignment')
            plt.subplot(1,2,2); plt.imshow(cv2.cvtColor(aligned_img2, cv2.COLOR_BGR2RGB)); plt.title('After Alignment')
            plt.show()
        
        # Recombine
        result = recombine_images(img1, aligned_img2, overlap_type)
        
        # Save result
        cv2.imwrite(output_path, result)
        print(f"Saved aligned result to: {output_path}")
        
        return True
        
    except Exception as e:
        print(f"Error processing {input_path}: {str(e)}")
        return False

# =============================================================================
# 5. BATCH PROCESSING EXAMPLE
# =============================================================================

if __name__ == "__main__":
    # Example usage:
    INPUT_DIR = "./sample"
    OUTPUT_DIR = "./output"
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Process all PNG files
    png_files = [f for f in os.listdir(INPUT_DIR) if f.endswith('.png')]
    
    for filename in png_files:
        input_path = os.path.join(INPUT_DIR, filename)
        output_path = os.path.join(OUTPUT_DIR, f"aligned_{filename}")
        
        success = process_overlapped_png(
            input_path,
            output_path,
            alignment_method='orb',  # or 'orb' for speed
            motion_type=cv2.MOTION_AFFINE,
            visualize=True  # Set True to debug
        )
        
        if not success:
            print(f"Failed to process {filename}")
    
    print("Batch processing complete!")