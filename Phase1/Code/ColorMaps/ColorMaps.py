import cv2
from sklearn.cluster import KMeans

def generate_color_map(img, num_clusters=16):
    img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    
    H, W, C = img_lab.shape
    data_matrix = img_lab.reshape((-1, 3))
    kmeans = KMeans(n_clusters=num_clusters, n_init='auto')
    labels = kmeans.fit_predict(data_matrix)
    color_map = labels.reshape((H, W))
    
    return color_map