import numpy as np
import cv2
import numpy as np
import cv2

def chi_square_gradient(input_map, bins, masks):
    H, W = input_map.shape
    num_masks = len(masks)
    num_orientations = num_masks // 2
    
    gradient_stack = []
    for i in range(num_orientations):
        mask_left = masks[i]
        mask_right = masks[i + num_orientations]
        chi_sq_dist = np.zeros((H, W), dtype=np.float64)
 
        for k in range(1, bins + 1):
            tmp = (input_map == k).astype(np.float64)
            
            g_i = cv2.filter2D(tmp, cv2.CV_64F, mask_left)
            h_i = cv2.filter2D(tmp, cv2.CV_64F, mask_right)
            
            numerator = (g_i - h_i) ** 2
            denominator = (g_i + h_i) + 1e-7
            chi_sq_dist += numerator / denominator
            
        chi_sq_dist *= 0.5
        gradient_stack.append(chi_sq_dist)
       
    return np.stack(gradient_stack, axis=-1)