import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional
import warnings

# =============================================================================
# ENHANCED VISUALIZATION FUNCTIONS
# =============================================================================

def apply_clahe(img: np.ndarray) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization"""
    if img.ndim == 3:
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        img_gray = img.copy()
    
    # Ensure uint8
    if img_gray.max() <= 1.0:
        img_gray = (img_gray * 255).astype(np.uint8)
    else:
        img_gray = img_gray.astype(np.uint8)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img_gray)

def create_color_overlay(img1: np.ndarray, img2: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """
    Create HIGHLY DISTINCT color-coded overlay
    - Drone: Cyan/Blue base (grayscale with blue tint)
    - CHM: Bright Magenta/Green overlay
    - Overlap: White/Yellow = good alignment
    
    Args:
        img1: Drone image (RGB or grayscale)
        img2: CHM image (grayscale)
        alpha: Blend factor
    """
    # Ensure both are 3-channel
    if img1.ndim == 2:
        img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
    if img2.ndim == 2:
        img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
    
    # Ensure same size
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    
    # Apply CLAHE to both for better contrast
    img1_clahe = apply_clahe(img1)
    img2_clahe = apply_clahe(img2)
    
    # Convert to float
    img1_f = img1_clahe.astype(np.float32) / 255.0
    img2_f = img2_clahe.astype(np.float32) / 255.0
    
    # Create distinct color channels
    overlay = np.zeros((img1.shape[0], img1.shape[1], 3), dtype=np.float32)
    
    # Drone as CYAN (strong in blue and green)
    overlay[:, :, 0] = img1_f * (1 - alpha)  # Red channel
    overlay[:, :, 1] = img1_f * (1 - alpha)  # Green channel
    overlay[:, :, 2] = img1_f * (1 - alpha)  # Blue channel
    
    # CHM as MAGENTA (strong in red and blue)
    overlay[:, :, 0] += img2_f * alpha       # Red channel
    overlay[:, :, 1] += img2_f * 0.3 * alpha  # Green channel (dimmer)
    overlay[:, :, 2] += img2_f * alpha       # Blue channel
    
    # Clip and convert to uint8
    overlay = np.clip(overlay, 0, 1)
    return (overlay * 255).astype(np.uint8)

def create_enhanced_visualization(
    drone_img: np.ndarray,
    chm_img: np.ndarray,
    overlay_img: np.ndarray,
    title: str = "Alignment Result"
) -> np.ndarray:
    """
    Create a 2x2 visualization panel:
    Top-left: Drone (CLAHE enhanced)
    Top-right: CHM (Colorized)
    Bottom-left: Overlay (our distinct colors)
    Bottom-right: Edge difference map
    """
    # Prepare panels
    h, w = drone_img.shape[:2]
    vis = np.zeros((h * 2, w * 2, 3), dtype=np.uint8)
    
    # Top-left: Drone with CLAHE
    drone_clahe = apply_clahe(drone_img)
    drone_vis = cv2.cvtColor(drone_clahe, cv2.COLOR_GRAY2BGR)
    drone_vis = cv2.applyColorMap(drone_vis, cv2.COLORMAP_BONE)
    vis[0:h, 0:w] = drone_vis
    
    # Top-right: CHM colorized
    if chm_img.ndim == 3:
        chm_gray = cv2.cvtColor(chm_img, cv2.COLOR_BGR2GRAY)
    else:
        chm_gray = chm_img
    chm_vis = cv2.applyColorMap(chm_gray, cv2.COLORMAP_HOT)
    vis[0:h, w:w*2] = chm_vis
    
    # Bottom-left: Overlay
    vis[h:h*2, 0:w] = overlay_img
    
    # Bottom-right: Edge difference
    drone_gray = apply_clahe(drone_img)
    chm_gray = apply_clahe(chm_img)
    edges_drone = cv2.Canny(drone_gray, 50, 150)
    edges_chm = cv2.Canny(chm_gray, 50, 150)
    diff_edges = cv2.absdiff(edges_drone, edges_chm)
    diff_vis = cv2.applyColorMap(diff_edges, cv2.COLORMAP_JET)
    vis[h:h*2, w:w*2] = diff_vis
    
    # Add labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(vis, "DRONE (CLAHE)", (10, 30), font, 0.8, (255, 255, 255), 2)
    cv2.putText(vis, "CHM (Colorized)", (w + 10, 30), font, 0.8, (255, 255, 255), 2)
    cv2.putText(vis, "OVERLAY (Magenta=CHM, Cyan=Drone)", (10, h + 30), font, 0.8, (255, 255, 255), 2)
    cv2.putText(vis, "EDGE DIFFERENCE", (w + 10, h + 30), font, 0.8, (255, 255, 255), 2)
    
    return vis

# =============================================================================
# FIXED CORE ALIGNMENT FUNCTIONS (UNCHANGED)
# =============================================================================

def prepare_image(img: np.ndarray) -> np.ndarray:
    """Normalize any image to float32 grayscale [0,1] for processing"""
    if img is None:
        raise ValueError("Image is None")
    
    # Convert to grayscale if needed
    if img.ndim == 3:
        if img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        else:
            img = img.squeeze()
    
    # Normalize to [0, 1]
    img = img.astype(np.float32)
    if img.max() > 1.0:
        img /= 255.0
    
    return img

def compute_gradient_magnitude(img: np.ndarray) -> np.ndarray:
    """Compute gradient magnitude using Sobel operators"""
    gray = prepare_image(img)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=5)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=5)
    magnitude = np.sqrt(grad_x**2 + grad_y**2)
    return cv2.normalize(magnitude, None, 0, 1, cv2.NORM_MINMAX)

def compute_edge_map(img: np.ndarray) -> np.ndarray:
    """Compute Canny edges with distance transform"""
    gray = prepare_image(img)
    gray_uint8 = (gray * 255).astype(np.uint8)
    edges = cv2.Canny(gray_uint8, 50, 150)
    # Distance transform for smooth alignment target
    dt = cv2.distanceTransform(edges, cv2.DIST_L2, 5)
    return cv2.normalize(dt, None, 0, 1, cv2.NORM_MINMAX)

def warp_matrix_to_3x3(warp_2x3: np.ndarray) -> np.ndarray:
    """Convert 2x3 affine matrix to 3x3 homogeneous matrix"""
    warp_3x3 = np.eye(3, dtype=np.float32)
    warp_3x3[:2, :] = warp_2x3
    return warp_3x3

def warp_matrix_to_2x3(warp_3x3: np.ndarray) -> np.ndarray:
    """Convert 3x3 homogeneous matrix back to 2x3 affine matrix"""
    return warp_3x3[:2, :].astype(np.float32)

def combine_affine_matrices(mat2: np.ndarray, mat1: np.ndarray) -> np.ndarray:
    """
    Combine two affine transformations: mat2 @ mat1 (apply mat1 then mat2)
    Both inputs are 2x3 matrices, output is 2x3 matrix
    """
    # Convert to 3x3 homogeneous coordinates
    mat1_3x3 = warp_matrix_to_3x3(mat1)
    mat2_3x3 = warp_matrix_to_3x3(mat2)
    
    # Multiply: mat2 @ mat1 (apply mat1 first, then mat2)
    combined_3x3 = mat2_3x3 @ mat1_3x3
    
    # Convert back to 2x3
    return warp_matrix_to_2x3(combined_3x3)

def align_ecc(
    ref: np.ndarray, 
    mov: np.ndarray, 
    motion_type: int,
    warp_matrix_init: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, bool]:
    """
    Enhanced Correlation Coefficient alignment with fallback
    Returns: (warp_matrix_2x3, success)
    """
    if warp_matrix_init is None:
        warp_matrix = np.eye(2, 3, dtype=np.float32)
    else:
        warp_matrix = warp_matrix_init.copy()
    
    warp_matrix = warp_matrix.astype(np.float32)
    
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 2000, 1e-6)
    
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, warp_matrix = cv2.findTransformECC(
                ref, mov, warp_matrix, motion_type, criteria, None, 1
            )
        success = True
    except Exception as e:
        print(f"  ⚠️ ECC failed: {str(e)}. Using previous transform.")
        if warp_matrix_init is not None:
            warp_matrix = warp_matrix_init.copy()
        else:
            warp_matrix = np.eye(2, 3, dtype=np.float32)
        success = False
    
    return warp_matrix, success

def apply_affine_warp(img: np.ndarray, warp_matrix: np.ndarray) -> np.ndarray:
    """Apply affine transformation safely"""
    if img is None:
        print("  ⚠️ Image is None. Skipping warp.")
        return None
    
    if warp_matrix is None or warp_matrix.shape != (2, 3):
        print("  ⚠️ Invalid warp matrix. Skipping warp.")
        return img
    
    if np.isnan(warp_matrix).any() or np.isinf(warp_matrix).any():
        print("  ⚠️ Warp matrix contains NaN/Inf. Skipping warp.")
        return img
    
    h, w = img.shape[:2]
    if img.ndim == 3:
        return cv2.warpAffine(img, warp_matrix, (w, h), 
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    else:
        return cv2.warpAffine(img, warp_matrix, (w, h), 
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

def phase_correlation_align(ref: np.ndarray, mov: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Phase correlation for sub-pixel translation estimation"""
    ref_gray = prepare_image(ref)
    mov_gray = prepare_image(mov)
    
    # Ensure same size
    if ref_gray.shape != mov_gray.shape:
        mov_gray = cv2.resize(mov_gray, (ref_gray.shape[1], ref_gray.shape[0]))
    
    # Phase correlation returns shift and response
    shift, response = cv2.phaseCorrelate(ref_gray, mov_gray)
    dx, dy = shift
    
    print(f"  - Phase correlation: dx={dx:.3f}, dy={dy:.3f}, response={response:.4f}")
    
    # Create translation matrix
    warp_matrix = np.eye(2, 3, dtype=np.float32)
    warp_matrix[0, 2] = dx
    warp_matrix[1, 2] = dy
    
    return warp_matrix, dx, dy

def evaluate_alignment(ref: np.ndarray, aligned: np.ndarray) -> dict:
    """Compute alignment quality metrics"""
    ref_prep = prepare_image(ref)
    aligned_prep = prepare_image(aligned)
    
    # Mutual Information (approximate via correlation)
    mi = np.corrcoef(ref_prep.flatten(), aligned_prep.flatten())[0,1]**2
    
    # Normalized Cross-Correlation
    ncc = cv2.matchTemplate(ref_prep, aligned_prep, cv2.TM_CCOEFF_NORMED)[0,0]
    
    # Sum of Absolute Differences
    sad = np.mean(np.abs(ref_prep - aligned_prep))
    
    return {"MI": float(mi), "NCC": float(ncc), "SAD": float(sad)}

# =============================================================================
# ROBUST SEQUENTIAL PIPELINE WITH ENHANCED VISUALIZATION
# =============================================================================

class RobustSequentialAlignmentPipeline:
    def __init__(self, drone_img: np.ndarray, chm_img: np.ndarray):
        """
        Initialize with drone (RGB) and CHM (grayscale) images
        """
        self.drone = drone_img.copy()
        self.chm_original = chm_img.copy()
        self.current = prepare_image(chm_img)
        self.history = []
        self.warp_matrix_cumulative = np.eye(2, 3, dtype=np.float32)
        
        # Resize CHM to match drone if needed
        if self.drone.shape[:2] != self.chm_original.shape[:2]:
            print(f"Resizing CHM from {self.chm_original.shape[:2]} to {self.drone.shape[:2]}")
            self.chm_original = cv2.resize(
                self.chm_original, (self.drone.shape[1], self.drone.shape[0])
            )
            self.current = prepare_image(self.chm_original)
        
        # Convert drone to uint8 for output
        if self.drone.dtype != np.uint8:
            self.drone = (self.drone * 255).clip(0, 255).astype(np.uint8)
        
        print(f"Input shapes - Drone: {self.drone.shape}, CHM: {self.chm_original.shape}")
        print(f"Initial metrics: {evaluate_alignment(self.drone, self.chm_original)}")
        
    def run_sequential_alignment(
        self, 
        motion_type: int = cv2.MOTION_AFFINE,
        visualize: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
        """
        Execute three-stage alignment with enhanced visualization
        """
        print("\n" + "="*70)
        print("SEQUENTIAL ALIGNMENT PIPELINE (ROBUST + ENHANCED VISUALIZATION)")
        print("="*70)
        
        drone_gray = prepare_image(self.drone)
        current_gray = self.current.copy()
        
        step_configs = [
            ("Gradient", lambda: compute_gradient_magnitude(self.drone), compute_gradient_magnitude),
            ("Edge", lambda: compute_edge_map(self.drone), compute_edge_map),
            ("Phase", lambda: drone_gray, lambda x: prepare_image(x))
        ]
        
        overlays = []
        metrics_list = []
        warp_matrices = []
        
        for i, (step_name, get_ref_feature, get_mov_feature) in enumerate(step_configs):
            print(f"\n[Step {i+1}] {step_name}-based alignment...")
            
            # Get feature maps
            ref_feature = get_ref_feature()
            mov_feature = get_mov_feature(current_gray)
            
            # Ensure same size
            if ref_feature.shape != mov_feature.shape:
                mov_feature = cv2.resize(mov_feature, (ref_feature.shape[1], ref_feature.shape[0]))
            
            # Align
            if step_name == "Phase":
                warp_matrix, dx, dy = phase_correlation_align(ref_feature, mov_feature)
                success = True
            else:
                if warp_matrices:
                    init_matrix = warp_matrices[-1].copy()
                else:
                    init_matrix = self.warp_matrix_cumulative.copy()
                
                warp_matrix, success = align_ecc(ref_feature, mov_feature, motion_type, init_matrix)
                
                if not success and i == 1:
                    print("  ⚠️ Edge alignment failed. Using gradient result as fallback.")
                    warp_matrix = warp_matrices[-1].copy()
                elif not success and i == 0:
                    print("  ⚠️ Gradient alignment failed. Starting with identity.")
            
            # Store warp matrix
            warp_matrices.append(warp_matrix.copy())
            
            # Update cumulative transform
            self.warp_matrix_cumulative = combine_affine_matrices(
                warp_matrix, self.warp_matrix_cumulative
            )
            
            # Apply to current CHM
            current_gray = apply_affine_warp(current_gray, warp_matrix)
            
            # Evaluate
            metrics = evaluate_alignment(drone_gray, current_gray)
            metrics_list.append({
                "step": step_name, 
                "metrics": metrics, 
                "warp": warp_matrix,
                "success": success
            })
            
            print(f"  ✅ MI: {metrics['MI']:.4f} | NCC: {metrics['NCC']:.4f} | SAD: {metrics['SAD']:.4f}")
            
            # Create enhanced overlay
            overlay = create_color_overlay(self.drone, current_gray, alpha=0.4)
            overlays.append(overlay)
        
        print("\n" + "="*70)
        print("ALIGNMENT COMPLETE")
        print("="*70)
        
        # Convert back to original CHM dtype
        if self.chm_original.dtype == np.uint8:
            aligned_chm_final = (current_gray * 255).clip(0, 255).astype(np.uint8)
        else:
            aligned_chm_final = current_gray.astype(self.chm_original.dtype)
        
        final_overlay = create_color_overlay(self.drone, aligned_chm_final, alpha=0.4)
        
        # Create comprehensive 4-panel visualization
        if visualize:
            for idx, overlay in enumerate(overlays):
                step_name = metrics_list[idx]["step"]
                step_metrics = metrics_list[idx]["metrics"]
                
                # Create 4-panel visualization for each step
                vis_panel = create_enhanced_visualization(
                    self.drone,
                    self.chm_original if idx == 0 else aligned_chm_final,
                    overlay,
                    title=f"Step {idx+1}: {step_name} Alignment"
                )
                
                # # Add metrics text
                # cv2.putText(vis_panel, f"MI: {step_metrics['MI']:.4f}", (10, h*2 - 40), 
                #            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                # cv2.putText(vis_panel, f"NCC: {step_metrics['NCC']:.4f}", (10, h*2 - 20), 
                #            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                
                # Display or save
                plt.figure(figsize=(14, 10))
                plt.imshow(cv2.cvtColor(vis_panel, cv2.COLOR_BGR2RGB))
                plt.axis('off')
                plt.title(f"Step {idx+1}: {step_name} Alignment", fontsize=16, fontweight='bold')
                plt.tight_layout()
                plt.savefig(f'alignment_step_{idx+1}_{step_name.lower()}.png', dpi=150, bbox_inches='tight')
                plt.show()
        
        return aligned_chm_final, final_overlay, metrics_list

# =============================================================================
# DRIVER CODE
# =============================================================================

def main():
    """Example usage"""
    try:
        # Load drone image
        drone_path = './sample/image (3).png'
        drone_img = cv2.imread(drone_path)
        if drone_img is None:
            raise FileNotFoundError(f"Could not load drone image: {drone_path}")
        
        # Load CHM
        chm_path = './sample/image (2).png'
        chm_data = cv2.imread(chm_path, cv2.IMREAD_ANYDEPTH)
        if chm_data is None:
            raise FileNotFoundError(f"Could not load CHM: {chm_path}")
        
        # Normalize CHM to uint8
        if chm_data.dtype != np.uint8:
            chm_normalized = ((chm_data - chm_data.min()) / (chm_data.max() - chm_data.min()) * 255).astype(np.uint8)
        else:
            chm_normalized = chm_data
        
        # Run pipeline
        pipeline = RobustSequentialAlignmentPipeline(drone_img, chm_normalized)
        aligned_chm, final_overlay, metrics = pipeline.run_sequential_alignment(
            motion_type=cv2.MOTION_AFFINE,
            visualize=True
        )
        
        # Save results
        cv2.imwrite("aligned_chm_final.png", aligned_chm)
        cv2.imwrite("final_overlay.png", final_overlay)
        
        # Save final comprehensive visualization
        final_vis = create_enhanced_visualization(drone_img, chm_normalized, final_overlay, "Final Alignment")
        cv2.imwrite("final_comprehensive_vis.png", final_vis)
        
        # Print summary
        print("\n✅ Pipeline completed successfully!")
        print("\nFinal Metrics:")
        for m in metrics:
            status = "✅" if m["success"] else "⚠️"
            print(f"{status} {m['step']:8s}: MI={m['metrics']['MI']:.4f}, NCC={m['metrics']['NCC']:.4f}")
            
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()