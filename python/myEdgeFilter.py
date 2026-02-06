import numpy as np
import cv2
import os
from scipy import signal
from myImageFilter import myImageFilter

def myEdgeFilter(img0: np.ndarray, sigma: int) -> np.ndarray:
    # YOUR CODE HERE
    hsize = int(2 * np.ceil(3 * sigma) + 1)  # Given
    
    # 1D Gaussian
    g1d = signal.windows.gaussian(hsize, std=sigma)
    g1d = g1d / g1d.sum()
    
    # 2D Gaussian
    g2d = np.outer(g1d, g1d)
    g2d = g2d / g2d.sum()
    
    # Call convolution
    smooth = myImageFilter(img0, g2d)
    
    # Sobel filters
    sobel_x = np.array([[-1, 0, 1],
                        [-2, 0, 2],
                        [-1, 0, 1]], dtype=float)
    
    sobel_y = np.array([[ 1,  2,  1],
                        [ 0,  0,  0],
                        [-1, -2, -1]], dtype=float)
    
    filterX = myImageFilter(smooth, sobel_x)
    filterY = myImageFilter(smooth, sobel_y)
    
    # Gradient magnitude and theta
    magnitude = np.sqrt(filterX**2 + filterY**2)
    theta = np.arctan2(filterY, filterX) * (180.0 / np.pi)  # degrees
    
    # Remove redundancies, Normalization
    theta[theta < 0] += 180
    
    # Proper Non-Maximum Suppression
    nms = non_maximum_suppression2(magnitude, theta)
    
    # Normalize to 0–255 for img
    if nms.max() > 0:
        result = (nms / nms.max()) #was result = (nms / nms.max()) * 255
    else:
        result = np.zeros_like(nms)
    
    return result

def non_maximum_suppression2(magnitude: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """
    Vectorized version of non-maximum suppression for better performance.
    
    Args:
        magnitude: Gradient magnitude array
        theta: Gradient direction in degrees (0-180)
    
    Returns:
        Suppressed magnitude array
    """
    rows, cols = magnitude.shape
    nms = np.zeros_like(magnitude)
    
    # padding
    magnitude_pad = np.pad(magnitude, 1, mode='constant', constant_values=0)
    
    # Quantize angles
    angle = np.zeros_like(theta)
    angle[(theta >= 0) & (theta < 22.5) | (theta >= 157.5) & (theta <= 180)] = 0
    angle[(theta >= 22.5) & (theta < 67.5)] = 45
    angle[(theta >= 67.5) & (theta < 112.5)] = 90
    angle[(theta >= 112.5) & (theta < 157.5)] = 135
    
    # Check neighbors
    for i in range(1, rows + 1):  
        for j in range(1, cols + 1):
            current_angle = angle[i-1, j-1]  
            current_mag = magnitude_pad[i, j]
            
            if current_angle == 0:
                # Compare with east and west
                q = magnitude_pad[i, j + 1]
                r = magnitude_pad[i, j - 1]
            elif current_angle == 45:
                # Compare with NE and SW
                q = magnitude_pad[i - 1, j + 1]
                r = magnitude_pad[i + 1, j - 1]
            elif current_angle == 90:
                # Compare with north and south
                q = magnitude_pad[i - 1, j]
                r = magnitude_pad[i + 1, j]
            else:  # 135 degrees
                # Compare with NW and SE
                q = magnitude_pad[i - 1, j - 1]
                r = magnitude_pad[i + 1, j + 1]
            
            # Keep pixel if it's a local maximum along gradient direction
            if current_mag >= q and current_mag >= r:
                nms[i-1, j-1] = current_mag
    
    return nms

if __name__ == "__main__":
    # Path to your test image
    img_path = os.path.join("..", "data", "img01.jpg")
    
    # Load image in grayscale
    img0 = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE).astype(float)
    
    # Choose sigma (controls smoothing)
    sigma = 3
    
    # Run your edge filter
    edges = myEdgeFilter(img0, sigma)
    
    # Save result
    out_path = os.path.join("..", "results", "edgedetect5.png")
    cv2.imwrite(out_path, edges.astype(np.uint8))
    print(f"Filtered image saved to {out_path}")
    