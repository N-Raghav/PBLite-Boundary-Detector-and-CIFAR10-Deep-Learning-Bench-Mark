import numpy as np
import matplotlib.pyplot as plt
import os

def oriented_dog(ksize, sigma, theta):
    half_size = ksize // 2
    x, y = np.meshgrid(np.arange(-half_size, half_size+1), np.arange(-half_size, half_size+1))
    u = x * np.cos(theta) + y * np.sin(theta)
    v = -x * np.sin(theta) + y * np.cos(theta)
    gaussian = np.exp(-(u**2 + v**2) / (2 * sigma**2))
    derivative = -(u / (sigma**2)) * gaussian
    return derivative

def generate_dog_filters(viz_filename="DoG.png"):
    scales = [1, 3]
    num_orientations = 16
    dog_filters = []     
    
    max_sigma = max(scales)
    ksize = int(np.ceil(6 * max_sigma))
    if ksize % 2 == 0: ksize += 1 
    print(f"Using fixed Kernel Size: {ksize}x{ksize}")

    fig, axes = plt.subplots(len(scales), num_orientations, figsize=(20, 4))
    
    for i, sigma in enumerate(scales):
        for j in range(num_orientations):
            angle = np.deg2rad(j * (360 / num_orientations))
            raw_filter = oriented_dog(ksize, sigma, angle)
            dog_filters.append(raw_filter)
            ax = axes[i, j]
            ax.imshow(raw_filter, cmap='gray', aspect='auto')
            ax.axis('off') 
    
    save_dir = "Filters"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    full_save_path = os.path.join(save_dir, viz_filename)
    
    plt.savefig(full_save_path, pad_inches=0)
    plt.close()
    print(f"Saved {full_save_path}")
   
    return dog_filters

