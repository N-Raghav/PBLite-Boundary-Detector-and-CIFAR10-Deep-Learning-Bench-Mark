import cv2
import numpy as np

def pb_lite(Tg, Bg, Cg, canny_path, sobel_path):
    canny = cv2.imread(canny_path, cv2.IMREAD_GRAYSCALE)
    sobel = cv2.imread(sobel_path, cv2.IMREAD_GRAYSCALE)
    
    if canny is None or sobel is None:
        print(f"Warning: Baselines not found at {canny_path} or {sobel_path}")
        return None

    canny = canny.astype(np.float64) / 255.0
    sobel = sobel.astype(np.float64) / 255.0

    def norm(img):
        return cv2.normalize(img, None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_64F)

    Tg_n = norm(Tg)
    Bg_n = norm(Bg)
    Cg_n = norm(Cg)

    
    feature_mean = (Tg_n + Bg_n + Cg_n) / 3.0
    baseline_avg = (0.5 * canny) + (0.5 * sobel)
    
    pb_edges = np.multiply(feature_mean, baseline_avg) 
    
    return pb_edges