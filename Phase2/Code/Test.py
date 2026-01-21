#!/usr/bin/env python3

"""
RBE/CS549 Spring 2022: Computer Vision
Homework 0: Alohomora: Phase 2 Starter Code

Colab file can be found at:
    https://colab.research.google.com/drive/1FUByhYCYAfpl8J9VxMQ1DcfITpY8qgsF

Author(s):
Prof. Nitin J. Sanket (nsanket@wpi.edu), Lening Li (lli4@wpi.edu), Gejji, Vaishnavi Vivek (vgejji@wpi.edu)
Robotics Engineering Department,
Worcester Polytechnic Institute

Code adapted from CMSC733 at the University of Maryland, College Park.
"""


# Dependencies:
# opencv, do (pip install opencv-python)
# skimage, do (apt install python-skimage)

import cv2
import os
import sys
import glob
import random
from skimage import data, exposure, img_as_float
import matplotlib.pyplot as plt
import numpy as np
import time
from torchvision.transforms import ToTensor, Compose, Normalize
import argparse
import shutil
import string
import math 
from sklearn.metrics import confusion_matrix
import torch
from torchvision.datasets import CIFAR10
from tqdm import tqdm
from Network.Network import  CIFAR10Model,VGGNet,ResNet,ResNeXt,DenseNet


# Don't generate pyc codes
sys.dont_write_bytecode = True

def SetupAll():
    """
    Outputs:
    ImageSize - Size of the Image
    """
    # Image Input Shape
    ImageSize = [32, 32, 3]

    return ImageSize

def StandardizeInputs(Img):
    ##########################################################################
    # Add any standardization or cropping/resizing if used in Training here!
    ##########################################################################
    return Img

def ReadImages(Img):
    """
    Outputs:
    I1Combined - I1 image after any standardization and/or cropping/resizing to ImageSize
    I1 - Original I1 image for visualization purposes only
    """
    I1 = Img

    if(I1 is None):
        # OpenCV returns empty list if image is not read!
        print('ERROR: Image I1 cannot be read')
        sys.exit()

    I1S = StandardizeInputs(np.float32(I1))

    I1Combined = np.expand_dims(I1S, axis=0)

    return I1Combined, I1


def Accuracy(Pred, GT):
    """
    Inputs:
    Pred are the predicted labels
    GT are the ground truth labels
    Outputs:
    Accuracy in percentage
    """
    return (np.sum(np.array(Pred)==np.array(GT))*100.0/len(Pred))

def ReadLabels(LabelsPathTest, LabelsPathPred):
    if(not (os.path.isfile(LabelsPathTest))):
        print('ERROR: Test Labels do not exist in '+LabelsPathTest)
        sys.exit()
    else:
        LabelTest = open(LabelsPathTest, 'r')
        LabelTest = LabelTest.read()
        LabelTest = map(float, LabelTest.split())

    if(not (os.path.isfile(LabelsPathPred))):
        print('ERROR: Pred Labels do not exist in '+LabelsPathPred)
        sys.exit()
    else:
        LabelPred = open(LabelsPathPred, 'r')
        LabelPred = LabelPred.read()
        LabelPred = map(float, LabelPred.split())

    return LabelTest, LabelPred

def ConfusionMatrix(LabelsTrue, LabelsPred):
    """
    LabelsTrue - True labels
    LabelsPred - Predicted labels
    """

    # Get the confusion matrix using sklearn.
    LabelsTrue, LabelsPred = list(LabelsTrue), list(LabelsPred)
    cm = confusion_matrix(y_true=LabelsTrue,  
                          y_pred=LabelsPred)  

    # Print the confusion matrix as text.
    print("Confusion Matrix:")
    for i in range(10):
        print(str(cm[i, :]) + ' ({0})'.format(i))

    # Print the class-numbers for easy reference.
    class_numbers = [" ({0})".format(i) for i in range(10)]
    print("Classes:" + "".join(class_numbers))

    print('Accuracy: '+ str(Accuracy(LabelsPred, LabelsTrue)) + '%')


def TestOperation(ImageSize, ModelPath, TestSet, LabelsPathPred):
    """
    Inputs:
    ImageSize is the size of the image
    ModelPath - Path to load trained model from
    TestSet - The test dataset
    LabelsPathPred - Path to save predictions
    Outputs:
    Predictions written to /content/data/TxtFiles/PredOut.txt
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Predict output with forward pass, MiniBatchSize for Test is 1
    #model = CIFAR10Model(InputSize=3*32*32,OutputSize=10)
    #model = VGGNet(InputSize=3*32*32,OutputSize=10)
    #model= ResNet(InputSize=3*32*32,OutputSize=10)
    #model= ResNeXt(InputSize=3*32*32,OutputSize= 10)
    model= DenseNet(InputSize=3*32*32,OutputSize=10)
    model = model.to(device)


    if not os.path.exists(ModelPath):
        print(f"Error: Model file not found at {ModelPath}")
        sys.exit(1)

    CheckPoint = torch.load(ModelPath)
    model.load_state_dict(CheckPoint['model_state_dict'])
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Number of trainable parameters: {num_params}')
    OutSaveT = open(LabelsPathPred, 'w')
    TrueLabels = []
    PredLabels = []
    model.eval()

    with torch.no_grad():
        for count in tqdm(range(len(TestSet))):
            Img, Label = TestSet[count]

            Img = Img.unsqueeze(0).to(device)

            PredT = torch.argmax(model(Img)).item()

            OutSaveT.write(str(PredT)+'\n')

            PredLabels.append(PredT)
            TrueLabels.append(Label)

    OutSaveT.close()

    return TrueLabels, PredLabels


def main():
    """
    Inputs:
    None
    Outputs:
    Prints out the confusion matrix with accuracy
    """

    # Parse Command Line arguments
    Parser = argparse.ArgumentParser()
    Parser.add_argument('--ModelPath', dest='ModelPath', default='../Checkpoints/49model.ckpt', help='Path to load latest model from, Default:ModelPath')
    Parser.add_argument('--LabelsPath', dest='LabelsPath', default='./TxtFiles/PredOut.txt', help='Path of labels file, Default:./TxtFiles/LabelsTest.txt')
    Parser.add_argument('--Dataset', dest='Dataset', default='Test', choices=['Train', 'Test'], help='Run on Train or Test data')

    Args = Parser.parse_args(args=[])
    ModelPath = Args.ModelPath
    LabelsPath = Args.LabelsPath


    ImageSize = SetupAll()

    LabelsPathPred = './TxtFiles/PredOut.txt'
    os.makedirs('./TxtFiles/', exist_ok=True)

    transform_test = Compose([
        ToTensor(),
        Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    if Args.Dataset == 'Train':
        print("Loading TRAINING Data for Confusion Matrix...")
        DataSet = CIFAR10(root='data/', train=True, transform=transform_test)
    else:
        print("Loading TEST Data for Confusion Matrix...")
        DataSet = CIFAR10(root='data/', train=False, transform=transform_test)

    TrueLabels, PredLabels = TestOperation(ImageSize, ModelPath, DataSet, LabelsPathPred)
    ConfusionMatrix(TrueLabels, PredLabels)

if __name__ == '__main__':
    main()