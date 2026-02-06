#import numpy as np

#def myImageFilter(img0, h):
    # YOUR CODE HERE

import numpy as np
import cv2
import os

def myImageFilter(img0: np.ndarray, h: np.ndarray): 

    # check h is odd size
    assert h.shape[0] % 2 == 1 and h.shape[1] % 2 == 1, "Filter dimensions must be (assumed) odd." #[0] and [1] to check the full 2d shape

    # Dimensions
    m, n = img0.shape
    kh, kw = h.shape
    pad_h, pad_w = kh // 2, kw // 2

    # Padding
    padded = np.pad(img0, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")

    # Prepare output
    img1 = np.zeros_like(img0, dtype=float)

    # Flip kernel for convolution
    h_flipped = np.flipud(np.fliplr(h))

    # Convolution with two loops
    for i in range(m):
        for j in range(n):
            region = padded[i:i+kh, j:j+kw]
            img1[i, j] = np.sum(region * h_flipped)

    return img1


if __name__ == "__main__":
    
    # Load grayscale image
    img_path = os.path.join("..", "data", "img01.jpg")
    img0 = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE).astype(float)

    # Example filter (3x3 blur)
    h = np.ones((3,3)) / 9.0

    # Apply filter
    img1 = myImageFilter(img0, h)

    # Clip to 0–255 and convert back to uint8
    img1_out = np.clip(img1, 0, 255).astype(np.uint8)

    # Save to results folder
    out_path = os.path.join("..","results", "filter1.png")
    cv2.imwrite(out_path, img1_out)

    print(f"Filtered image saved to {out_path}")
