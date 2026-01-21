#https://en.wikipedia.org/wiki/Gabor_filter for reference
import os
import numpy as np
import matplotlib.pyplot as plt

def gabor_filter(ksize,sigma,theta,lambd,psi,gamma):
    half_size = ksize // 2
    x,y= np.meshgrid(np.arange(-half_size,half_size+1), np.arange(-half_size,half_size+1))
    sigma_x=sigma
    sigma_y=float(sigma)/gamma
    x_theta=x*np.cos(theta)+y*np.sin(theta)
    y_theta=-x*np.sin(theta)+y*np.cos(theta)
    gabor = np.exp(
        -0.5 * (x_theta**2 / sigma_x**2 + y_theta**2 / sigma_y**2)
    ) * np.cos(2 * np.pi / lambd * x_theta + psi)
    return gabor

def generate_gabor_filters(viz_filename="Gabor.png"):
    sigmas = [3, 5, 7, 9, 11]
    lambdas = [5, 8, 11, 14, 17]
    num_orientations = 8
    gamma = 0.5
    psi = 0
    
    max_sigma = max(sigmas)
    ksize = int(np.ceil(6 * max_sigma))
    if ksize % 2 == 0: ksize += 1
    print(f"Using fixed Kernel Size: {ksize}x{ksize}")
    
    gabor = []   
    n_rows = len(sigmas)
    n_cols = num_orientations
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 10))

    for i in range(n_rows):
        current_sigma = sigmas[i]
        current_lambda = lambdas[i]
        
        for j in range(n_cols):
            theta = np.deg2rad(j * (180 / num_orientations))
            
            raw_filter = gabor_filter(ksize, current_sigma, theta, current_lambda, psi, gamma)
            gabor.append(raw_filter)
            
    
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
    
    return gabor