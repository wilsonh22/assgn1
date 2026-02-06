import numpy as np
import matplotlib.pyplot as plt
import cv2
import os

def myHoughTransform(img_threshold: np.ndarray, rho_res: float, theta_res: float):
    # YOUR CODE HERE
    """
    Vectorized Hough Transform.
    
    Returns:
    img_hough : ndarray
        Hough transform accumulator matrix
    rho_scale : ndarray
        Array of rho values
    theta_scale : ndarray
        Array of theta values
    """
    rows, cols = img_threshold.shape
    
    # Theta range np.arange(start, stop, step)
    #theta_scale = np.arange(0, np.pi, theta_res)    #180°
    theta_scale = np.arange(0, 2*np.pi, theta_res)   #360
    num_theta = len(theta_scale)
    
    # Max rho  np.arange(start, stop, step)
    max_rho = np.sqrt((rows)**2 + (cols)**2)
    rho_scale = np.arange(0, max_rho + rho_res, rho_res)
    num_rho = len(rho_scale)
    
    # Accumulator
    img_hough = np.zeros((num_rho, num_theta), dtype=np.uint64)
    
    # Find edge pixels
    edge_y, edge_x = np.where(img_threshold > 0)
   
    """
    # Precompute cos and sin for all theta
    cos_t = np.cos(theta_scale)
    sin_t = np.sin(theta_scale)
    
    # Vectorized voting
    for x, y in zip(edge_x, edge_y):
        # Compute rho for all theta at once
        rhos = x * cos_t + y * sin_t
        # Only positive rho
        valid_idx = rhos >= 0
        rho_idx = np.round(rhos[valid_idx] / rho_res).astype(int)
        theta_idx = np.arange(num_theta)[valid_idx]
        # Increment accumulator
        img_hough[rho_idx, theta_idx] += 1
        
        """

    
    #tAKE wayyyy too long use vecroized instead

    # For each edge pix, vote for all possible lines it could be on 
    for i in range(len(edge_x)): 
        x = edge_x[i]
        y = edge_y[i] 

        for j in range(num_theta): 
            theta = theta_scale[j] 

            # Calculate rho 
            # where is rho = x*cos(theta) + y*sin(theta) 
            rho = x * np.cos(theta) + y * np.sin(theta)
            
            # Only count votes non-negative rho values 
            if rho >= 0: 
                # Find closest rho bin 
                #rho_idx = int(np.round(rho / rho_res)) 
                rho_idx = int(np.round((rho - rho_scale[0]) / rho_res))


                # check within bounds 
                if 0 <= rho_idx < num_rho: 
                    # Cast vote in accumulator 
                    img_hough[rho_idx, j] += 1
     
    
    return img_hough, rho_scale, theta_scale

if __name__ == "__main__":
    # Path to your test image
    img_path = os.path.join("..", "data", "img01.jpg")
    
    # Load grayscale image
    img0 = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE).astype(float)
    
    # Normalize and threshold
    img_norm = (img0 - img0.min()) / (img0.max() - img0.min())
    edges = (img_norm > 0.3).astype(float)
    
    # Hough parameters
    rho_res = 1
    theta_res = np.pi / 180
    
    # Compute Hough Transform
    hough_img, rho_scale, theta_scale = myHoughTransform(edges, rho_res, theta_res)
    
    # Save Hough Transform image
    out_path = os.path.join("..", "results", "hough_result2.png")
    plt.imshow(hough_img, cmap='hot', aspect='auto',
               extent=[0, 360, rho_scale[-1], 0])
    plt.axis('off')
    plt.savefig(out_path, bbox_inches='tight', pad_inches=0)
    plt.close()
    print(f"Hough transform image saved to {out_path}")
