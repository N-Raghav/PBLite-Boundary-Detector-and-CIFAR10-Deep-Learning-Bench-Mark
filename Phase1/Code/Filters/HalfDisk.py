import numpy as np
import matplotlib.pyplot as plt
import os

def generate_half_disk_masks(scales, num_orientations=16, viz_filename="HDMasks.png"):
    masks = []
    max_radius = max(scales)
    ksize = 2 * max_radius + 1
    
    print(f"Using Mask Size: {ksize}x{ksize}")
    n_total = len(scales) * num_orientations
    n_cols = num_orientations
    n_rows = len(scales)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols, n_rows))
    
    for i, radius in enumerate(scales):
        for j in range(num_orientations):
            angle = np.deg2rad(j * (360 / num_orientations))
            center = ksize // 2
            y, x = np.meshgrid(np.arange(ksize), np.arange(ksize))
            y = y - center
            x = x - center
            
            u = x * np.cos(angle) + y * np.sin(angle)
            v = -x * np.sin(angle) + y * np.cos(angle)
            
            dist_sq = x**2 + y**2
            in_circle = dist_sq <= radius**2
            in_half = v >= 0
            
            mask = (in_circle & in_half).astype(np.uint8)
            masks.append(mask)
            
            if n_rows > 1:
                ax = axes[i, j]
            else:
                ax = axes[j]
            
            ax.imshow(mask, cmap='gray', aspect='auto')
            ax.axis('off')

    save_dir = "Filters"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    # Combine folder and filename
    full_save_path = os.path.join(save_dir, viz_filename)
    
    plt.savefig(full_save_path, pad_inches=0)
    plt.close()
    print(f"Saved {full_save_path}")
    
    return masks
