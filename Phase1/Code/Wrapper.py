#!/usr/bin/env python3

"""
RBE/CS549 Spring 2022: Computer Vision
Homework 0: Alohomora: Phase 1 Starter Code

Colab file can be found at:
	https://colab.research.google.com/drive/1FUByhYCYAfpl8J9VxMQ1DcfITpY8qgsF

Author(s): 
Prof. Nitin J. Sanket (nsanket@wpi.edu), Lening Li (lli4@wpi.edu), Gejji, Vaishnavi Vivek (vgejji@wpi.edu)
Robotics Engineering Department,
Worcester Polytechnic Institute

Code adapted from CMSC733 at the University of Maryland, College Park.
"""

# Code starts here:

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from Filters.DoG import generate_dog_filters
from Filters.LM import generate_lm_bank, save_lm_image
from Filters.Gabor import generate_gabor_filters
from Filters.HalfDisk import generate_half_disk_masks
from TextonMaps.TextonMap import generate_texton_map
from BrightnessMaps.BrightnessMap import generate_brightness_map
from ColorMaps.ColorMaps import generate_color_map 
from Gradient.ChiSquareGradient import chi_square_gradient
from Pblite.Pblite import pb_lite
import argparse 


def main():
    #Default Arguments	
	Parser = argparse.ArgumentParser()
	Parser.add_argument('--InputPath', default='./BSDS500/Images', help='Path to the input images folder')
	Parser.add_argument('--OutputPath', default='./Output', help='Path to save output images')
	Args = Parser.parse_args()
	input_path = Args.InputPath
	output_path = Args.OutputPath

	"""
	Generate Difference of Gaussian Filter Bank: (DoG)
	Display all the filters in this filter bank and save image as DoG.png
	"""
	dog_filters = generate_dog_filters(viz_filename="DoG.png")

	"""
	Generate Leung-Malik Filter Bank: (LM)
	Display all the filters in this filter bank and save image as LM.png
	"""
	scales_lms = [1, np.sqrt(2), 2, 2*np.sqrt(2)]
	bank_lms = generate_lm_bank(scales=scales_lms)
	save_lm_image(bank_lms, filename="LMS.png")
    
	scales_lml = [np.sqrt(2), 2, 2 * np.sqrt(2), 4]
	bank_lml = generate_lm_bank(scales_lml)
	save_lm_image(bank_lml, "LML.png")

	"""
	Generate Gabor Filter Bank: (Gabor)
	Display all the filters in this filter bank and save image as Gabor.png
	"""
	gabor_filters = generate_gabor_filters(viz_filename="Gabor.png")

	"""
	Generate Half-disk masks
	Display all the Half-disk masks and save image as HDMasks.png
	"""

	hd_masks=generate_half_disk_masks(scales=[5, 10, 15], num_orientations=16, viz_filename="HDMasks.png")	

	"""
	Read Sobel Baseline
	Read Canny Baseline
	"""
	canny_folder = "/home/solvedcandle/Desktop/CV/rnallaperumal_hw0/Phase1/BSDS500/CannyBaseline"
	sobel_folder = "/home/solvedcandle/Desktop/CV/rnallaperumal_hw0/Phase1/BSDS500/SobelBaseline"
	pb_output_folder = "/home/solvedcandle/Desktop/CV/rnallaperumal_hw0/Phase1/Code/Pblite"
	os.makedirs(pb_output_folder, exist_ok=True)
	


	"""
	Generate Texton Map
	Filter image using oriented gaussian filter bank
	Generate texture ID's using K-means clustering
	Display texton map and save image as TextonMap_ImageName.png
	Generate Texton Gradient (Tg)
	Perform Chi-square calculation on Texton Map
	Display Tg and save image as Tg_ImageName.png
	"""
	source_folder = "/home/solvedcandle/Desktop/CV/rnallaperumal_hw0/Phase1/BSDS500/Images"
	
	filter_bank = dog_filters + bank_lms + bank_lml + gabor_filters
	for i in range(1, 11):
		output_subfolder = "TextonMaps"
		filename = f"{i}.jpg"
		img_path = os.path.join(source_folder, filename)
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)        
		t_map = generate_texton_map(img,filter_bank, num_clusters=64)
		plt.figure(figsize=(10, 8))
		plt.imshow(t_map, cmap='jet')
		plt.axis('off')
		save_name = f"TextonMap_{i}.png"
		full_save_path = os.path.join(output_subfolder, save_name)
		plt.savefig(full_save_path, bbox_inches='tight', pad_inches=0)
		plt.close()
		print(f"Saved: {full_save_path}")

		output_subfolder = "Gradient"
		Tg = chi_square_gradient(t_map, bins=64, masks=hd_masks)
		Tg_mean = np.mean(Tg, axis=2)

		plt.figure(figsize=(10, 8))
		plt.imshow(Tg_mean)
		plt.axis('off')
		save_name = f"Tg_{i}.png"
		full_save_path = os.path.join(output_subfolder, save_name)
		plt.savefig(full_save_path, bbox_inches='tight', pad_inches=0)
		plt.close()
		print(f"Saved: {full_save_path}")

		"""
		Generate Brightness Map
		Perform brightness binning 
		Generate Brightness Gradient (Bg)
		Perform Chi-square calculation on Brightness Map
		Display Bg and save image as Bg_ImageName.png
		"""

		output_subfolder = "BrightnessMaps"
		filename = f"{i}.jpg"
		img_path = os.path.join(source_folder, filename)
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
		b_map = generate_brightness_map(img, num_clusters=16)
		plt.figure(figsize=(10, 8))
		plt.imshow(b_map) 
		plt.axis('off')
		save_name = f"BrightnessMap_{i}.png"
		full_save_path = os.path.join(output_subfolder, save_name)
		plt.savefig(full_save_path, bbox_inches='tight', pad_inches=0)
		plt.close()
		print(f"Saved {save_name}")

		output_subfolder = "Gradient"

		Bg = chi_square_gradient(b_map, bins=16, masks=hd_masks)
		Bg_mean = np.mean(Bg, axis=2)

		plt.figure(figsize=(10, 8))
		plt.imshow(Bg_mean, cmap='gray')
		plt.axis('off')
		save_name = f"Bg_{i}.png"
		full_save_path = os.path.join(output_subfolder, save_name)
		plt.savefig(full_save_path, bbox_inches='tight', pad_inches=0)
		plt.close()
		print(f"Saved: {full_save_path}")

		"""
		Generate Color Map
		Perform color binning or clustering
		Generate Color Gradient (Cg)
		Perform Chi-square calculation on Color Map
		Display Cg and save image as Cg_ImageName.png
		"""

		output_subfolder = "ColorMaps"
		filename = f"{i}.jpg"
		img_path = os.path.join(source_folder, filename)
		img = cv2.imread(img_path, cv2.IMREAD_COLOR)
		c_map = generate_color_map(img, num_clusters=16)
		
		plt.figure(figsize=(10, 8))
		plt.imshow(c_map, cmap='jet') 
		plt.axis('off')
		save_name = f"ColorMap_{i}.png"
		full_save_path = os.path.join(output_subfolder, save_name)
		plt.savefig(full_save_path, bbox_inches='tight', pad_inches=0)
		plt.close()
		print(f"Saved {save_name}")

		output_subfolder = "Gradient"
		Cg = chi_square_gradient(c_map, bins=16, masks=hd_masks)
		Cg_mean = np.mean(Cg, axis=2)
		plt.figure(figsize=(10, 8))
		plt.imshow(Cg_mean)
		plt.axis('off')
		save_name = f"Cg_{i}.png"
		full_save_path = os.path.join(output_subfolder, save_name)
		plt.savefig(full_save_path, bbox_inches='tight', pad_inches=0)
		plt.close()
		print(f"Saved: {full_save_path}")

		canny_path = os.path.join(canny_folder, f"{i}.png")
		sobel_path = os.path.join(sobel_folder, f"{i}.png")


		
		"""
		Combine responses to get pb-lite output
		Display PbLite and save image as PbLite_ImageName.png
		use command "cv2.imwrite(...)"
		"""
		pb_result = pb_lite(Tg_mean, Bg_mean, Cg_mean, canny_path, sobel_path)
	
		if pb_result is not None:
			plt.figure(figsize=(10, 8))
			plt.imshow(pb_result, cmap='gray')
			plt.axis('off')
			save_name = f"PbLite_{i}.png"
			full_save_path = os.path.join(pb_output_folder, save_name)
			pb_uint8 = (pb_result * 255).astype(np.uint8)
			cv2.imwrite(full_save_path, pb_uint8)
			plt.close() 
			print(f"   [Pb-lite] Saved {save_name}")


if __name__ == '__main__':
	main()
 


