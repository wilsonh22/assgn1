import os
import cv2
import numpy as np
from scipy.signal import convolve2d

def myImageFilter(img0, h):
    """
    Convolve a grayscale image with filter kernel h.
    """
    return convolve2d(img0, h, mode='same', boundary='symm')

if __name__ == "__main__":
    
    # Load grayscale image
    img_path = os.path.join("..", "data", "img01.jpg")
    img0 = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE).astype(float)

    # Example filter (3x3 blur)
    h = np.ones((3, 3)) / 9.0

    # Apply filter
    img1 = myImageFilter(img0, h)

    # Clip to 0–255 and convert back to uint8
    img1_out = np.clip(img1, 0, 255).astype(np.uint8)

    # Save to results folder
    out_path = os.path.join("..", "results", "filter1.png")
    cv2.imwrite(out_path, img1_out)

    print(f"✅ Filtered image saved to {out_path}")
