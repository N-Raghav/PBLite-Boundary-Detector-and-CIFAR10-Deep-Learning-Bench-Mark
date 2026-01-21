import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

def make_gaussian(ksize,sigma):
    half_size = ksize // 2
    x,y= np.meshgrid(np.arange(-half_size,half_size+1), np.arange(-half_size,half_size+1))
    gaussian=np.exp(-(x**2+y**2)/(2*sigma**2))
    return gaussian

def laplacian_of_gaussian(ksize,sigma):
    half_size = ksize//2
    x,y= np.meshgrid(np.arange(-half_size,half_size+1), np.arange(-half_size,half_size+1))
    norm=(x**2+y**2 - 2*sigma**2)
    gaussian=np.exp(-(x**2+y**2)/(2*sigma**2))
    log=norm * gaussian
    log=log - log.mean()
    return log

def elongated_filter(ksize,sigma,theta,order):
    half_size = ksize // 2
    x,y= np.meshgrid(np.arange(-half_size,half_size+1), np.arange(-half_size,half_size+1))
    sigma_x=sigma
    sigma_y=3*sigma
    u=x*np.cos(theta)+y*np.sin(theta)
    v=-x*np.sin(theta)+y*np.cos(theta)
    gaussian=np.exp(-((u**2)/(2*sigma_x**2) + (v**2)/(2*sigma_y**2)))
    if order==1:
        derivative=-(u/(sigma_x**2))*gaussian
    elif order==2:
        derivative=((u**2 - sigma_x**2)/(sigma_x**4))*gaussian
    else:
        raise ValueError("Order must be 1 or 2")
    return derivative

def generate_lm_bank(scales):
    filters=[]
    max_sigma=scales[-1] * 3
    ksize=int(np.ceil(6*max_sigma))
    if ksize%2==0: ksize+=1
    print(f"Using fixed Kernel Size: {ksize}x{ksize}")

    for sigma in scales[:3]:
        for i in range(6):
            angle=np.deg2rad(i*30)
            filter1=elongated_filter(ksize,sigma,angle,order=1)
            filters.append(filter1)
            filter2=elongated_filter(ksize,sigma,angle,order=2)
            filters.append(filter2)
    
    for sigma in scales:
            filters.append(laplacian_of_gaussian(ksize,sigma))
            filters.append(laplacian_of_gaussian(ksize,3*sigma))

    for sigma in scales:
            filters.append(make_gaussian(ksize,sigma))
    
    return filters

def save_lm_image(filters, filename):
    n_filters = len(filters)
    n_cols = 12 
    n_rows = int(np.ceil(n_filters / n_cols))
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 12 * (n_rows/n_cols)))
    axes_flat = axes.flatten()
    
    for i in range(len(axes_flat)):
        ax = axes_flat[i]
        if i < n_filters:
            ax.imshow(filters[i], cmap='gray')
        ax.axis('off')

    save_dir = "Filters"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    full_save_path = os.path.join(save_dir, filename)
    
    plt.savefig(full_save_path, pad_inches=0)
    plt.close()
    print(f"Saved {full_save_path}")