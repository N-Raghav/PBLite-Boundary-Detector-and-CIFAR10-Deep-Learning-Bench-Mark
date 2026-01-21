import numpy as np
import cv2
from sklearn.cluster import KMeans

def generate_texton_map(img, filter_bank, num_clusters):
    print(f"Applying {len(filter_bank)} filters to image...")
    responses = []
    for kernel in filter_bank:
        response = cv2.filter2D(img, cv2.CV_64F, kernel)
        responses.append(response)

    filter_stack = np.stack(responses, axis=-1)
    H, W, N = filter_stack.shape
    
    data_matrix = filter_stack.reshape((-1, N))
    
    print(f"Running K-Means (K={num_clusters}) on {H*W} pixels...")
    kmeans = KMeans(n_clusters=num_clusters, n_init='auto')
    labels = kmeans.fit_predict(data_matrix)
    texton_map = labels.reshape((H, W)) + 1
    
    return texton_map