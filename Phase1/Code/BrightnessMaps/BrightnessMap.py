from sklearn.cluster import KMeans

def generate_brightness_map(img, num_clusters=16):
    H, W = img.shape
    data_matrix = img.reshape((-1, 1))
    kmeans = KMeans(n_clusters=num_clusters, n_init='auto')
    labels = kmeans.fit_predict(data_matrix)
    b_map = labels.reshape((H, W))
    return b_map
