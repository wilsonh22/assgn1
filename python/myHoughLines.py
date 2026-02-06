import os
import cv2 # For cv2.dilate function
import numpy as np
import matplotlib.pyplot as plt
from myHoughTransform import myHoughTransform  # <-- import your vectorized version

def myHoughLines(H, nLines):
    # YOUR CODE HERE
    """Detect strongest lines using non-maximal suppression."""
    img_hough = H.astype(np.uint8)
    neighborhood = cv2.dilate(img_hough, np.ones((5, 5), np.uint8))

    local_max = (img_hough == neighborhood)

    suppressed = np.zeros_like(img_hough)
    suppressed[local_max] = img_hough[local_max]

    flat_indices = np.argsort(suppressed.ravel())[::-1]
    peak_indices = flat_indices[:nLines]

    rhos_idx, thetas_idx = np.unravel_index(peak_indices, img_hough.shape)
    return rhos_idx, thetas_idx


if __name__ == "__main__":
    img_path = os.path.join("..", "data", "img01.jpg")
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    # Normalize and threshold edges 
    img_norm = (img - img.min()) / (img.max() - img.min())
    edges = (img_norm > 0.3).astype(float)

    # Hough parameters
    rho_res = 1
    theta_res = np.pi / 180

    # Hough Transform 
    accumulator, rhos, thetas = myHoughTransform(edges, rho_res, theta_res)

    # Detect strong lines
    nLines = 10
    rhos_idx, thetas_idx = myHoughLines(accumulator, nLines)

    # Draw lines
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for rho_i, theta_i in zip(rhos_idx.flatten(), thetas_idx.flatten()):
        rho = rhos[rho_i]
        theta = thetas[theta_i]

        a = np.cos(theta)
        b = np.sin(theta)
        x0 = a * rho
        y0 = b * rho

        x1 = int(x0 + 1000 * (-b))
        y1 = int(y0 + 1000 * (a))
        x2 = int(x0 - 1000 * (-b))
        y2 = int(y0 - 1000 * (a))

        cv2.line(img_color, (x1, y1), (x2, y2), (0, 0, 255), 2)

    # Step 4: Save result
    out_path = os.path.join("..", "results", "hough_lines2b  .png")
    cv2.imwrite(out_path, img_color)
    print(f"Line visualization saved to {out_path}")
