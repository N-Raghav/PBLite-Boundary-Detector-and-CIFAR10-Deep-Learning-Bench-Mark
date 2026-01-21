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
# termcolor, do (pip install termcolor)


import torch
import torchvision
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
from torch.optim import AdamW
from torchvision.datasets import CIFAR10
import cv2
import sys
import os
import numpy as np
import random
import skimage
import PIL
import os
import glob
import random
from skimage import data, exposure, img_as_float
import matplotlib.pyplot as plt
import time
from torchvision.transforms import ToTensor
import argparse
import shutil
import string
from termcolor import colored, cprint
import math 
from tqdm import tqdm
import torch.nn as nn
import torchvision.transforms as transforms
from Misc.MiscUtils import *
from Misc.DataUtils import *
from Network.Network import  CIFAR10Model,VGGNet,ResNet,ResNeXt,DenseNet

# Don't generate pyc codes
sys.dont_write_bytecode = True

def PlotHistory(train_loss, test_loss, train_acc, test_acc):
    epochs = range(1, len(train_loss) + 1)
    plt.figure(figsize=(12, 5))

    # Plot Loss (Now includes Test Loss)
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_loss, 'r-', label='Train Loss')
    plt.plot(epochs, test_loss, 'g-', label='Test Loss') # Added Test Loss line
    plt.xlabel('Epochs'); plt.ylabel('Loss'); plt.legend(); plt.grid(True)

    # Plot Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_acc, 'b-', label='Train Acc')
    plt.plot(epochs, test_acc, 'g-', label='Test Acc')
    plt.xlabel('Epochs'); plt.ylabel('Accuracy (%)'); plt.legend(); plt.grid(True)

    plt.savefig('training_plots.png')
    print("Plots saved to training_plots.png")

def PrettyPrint(NumEpochs, DivTrain, MiniBatchSize, NumTrainSamples, LatestFile):
    """
    Prints all stats with all arguments
    """
    print('Number of Epochs Training will run for ' + str(NumEpochs))
    print('Factor of reduction in training data is ' + str(DivTrain))
    print('Mini Batch Size ' + str(MiniBatchSize))
    print('Number of Training Images ' + str(NumTrainSamples))
    if LatestFile is not None:
        print('Loading latest checkpoint with the name ' + LatestFile)

def TrainOperation(TrainLabels, NumTrainSamples, ImageSize,
                   NumEpochs, MiniBatchSize, SaveCheckPoint, CheckPointPath,
                   DivTrain, LatestFile, TrainSet, TestSet, LogsPath):
    """
    Inputs:
    TrainLabels - Labels corresponding to Train/Test
    NumTrainSamples - length(Train)
    ImageSize - Size of the image
    NumEpochs - Number of passes through the Train data
    MiniBatchSize is the size of the MiniBatch
    SaveCheckPoint - Save checkpoint every SaveCheckPoint iteration in every epoch, checkpoint saved automatically after every epoch
    CheckPointPath - Path to save checkpoints/model
    DivTrain - Divide the data by this number for Epoch calculation, use if you have a lot of dataor for debugging code
    LatestFile - Latest checkpointfile to continue training
    TrainSet - The training dataset
    LogsPath - Path to save Tensorboard Logs
    Outputs:
    Saves Trained network in CheckPointPath and Logs to LogsPath
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")
    # Initialize the model
    #model = CIFAR10Model(InputSize=3*32*32,OutputSize=10)
    #model = VGGNet(InputSize=3*32*32,OutputSize=10)
    # Initialize model and move to device
    #model = ResNet(InputSize=3*32*32, OutputSize=10).to(device)
    #model= ResNeXt(InputSize=3*32*32,OutputSize=10)
    model= DenseNet(InputSize=3*32*32,OutputSize=10)
    model = model.to(device)

    # Print Params
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Number of trainable parameters: {num_params}')

    ###############################################
    # Fill your optimizer of choice here!
    ###############################################
    # Adam Optimizer with learning rate 0.001
    Optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    #scheduler = torch.optim.lr_scheduler.StepLR(Optimizer, step_size=20, gamma=0.1)



    # Tensorboard
    Writer = SummaryWriter(LogsPath)

    # Use DataLoaders for "Whole Dataset" processing
    train_loader = torch.utils.data.DataLoader(TrainSet, batch_size=MiniBatchSize, shuffle=True, num_workers=2)
    test_loader = torch.utils.data.DataLoader(TestSet, batch_size=MiniBatchSize, shuffle=False, num_workers=2)

    # History lists for plotting (Added test_loss_hist)
    train_loss_hist, test_loss_hist = [], []
    train_acc_hist, test_acc_hist = [], []

    StartEpoch = 0
    if LatestFile is not None:
        CheckPoint = torch.load(CheckPointPath + LatestFile + '.ckpt')
        # Extract only numbers from the name
        StartEpoch = int(''.join(c for c in LatestFile.split('a')[0] if c.isdigit())) + 1
        model.load_state_dict(CheckPoint['model_state_dict'])
        Optimizer.load_state_dict(CheckPoint['optimizer_state_dict'])
        print('Loaded latest checkpoint with the name ' + LatestFile + '....')
    else:
        print('New model initialized....')

    for epoch in range(StartEpoch, NumEpochs):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        #print(f"Current Learning Rate: {scheduler.get_last_lr()[0]}")

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = nn.CrossEntropyLoss()(outputs, labels)

            Optimizer.zero_grad()
            loss.backward()
            Optimizer.step()

            # Track Total Loss & Accuracy
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

        # --- TEST LOOP (Whole Dataset) ---
        model.eval()
        running_test_loss = 0.0 # Track Test Loss
        correct_test = 0
        total_test = 0

        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                # Calculate Test Loss
                loss = nn.CrossEntropyLoss()(outputs, labels)
                running_test_loss += loss.item() * images.size(0)

                _, predicted = torch.max(outputs.data, 1)
                total_test += labels.size(0)
                correct_test += (predicted == labels).sum().item()

        # Metrics
        epoch_loss = running_loss / total_train
        epoch_test_loss = running_test_loss / total_test # Average Test Loss
        epoch_acc = 100 * correct_train / total_train
        test_acc = 100 * correct_test / total_test

        # Update History
        train_loss_hist.append(epoch_loss)
        test_loss_hist.append(epoch_test_loss)
        train_acc_hist.append(epoch_acc)
        test_acc_hist.append(test_acc)

        print(f"Loss: {epoch_loss:.4f} | Test Loss: {epoch_test_loss:.4f} | Train Acc: {epoch_acc:.2f}% | Test Acc: {test_acc:.2f}%")

        # Tensorboard
        Writer.add_scalar('Loss/train', epoch_loss, epoch)
        Writer.add_scalar('Loss/test', epoch_test_loss, epoch)
        Writer.add_scalar('Accuracy/train', epoch_acc, epoch)
        Writer.add_scalar('Accuracy/test', test_acc, epoch)
        Writer.flush()

        # Save Checkpoint
        SaveName = CheckPointPath + str(epoch) + 'model.ckpt'
        torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': Optimizer.state_dict(), 'loss': epoch_loss}, SaveName)
        print('\n' + SaveName + ' Model Saved...')
        #scheduler.step()

    # Plot at the end
    PlotHistory(train_loss_hist, test_loss_hist, train_acc_hist, test_acc_hist)

def main():
    """
    Inputs:
    None
    Outputs:
    Runs the Training and testing code based on the Flag
    """
    # Parse Command Line arguments
    Parser = argparse.ArgumentParser()
    Parser.add_argument('--CheckPointPath', default='../Checkpoints/', help='Path to save Checkpoints, Default: ../Checkpoints/')
    Parser.add_argument('--NumEpochs', type=int, default=50, help='Number of Epochs to Train for, Default:50')
    Parser.add_argument('--DivTrain', type=int, default=1, help='Factor to reduce Train data by per epoch, Default:1')
    Parser.add_argument('--MiniBatchSize', type=int, default=1, help='Size of the MiniBatch to use, Default:1')
    Parser.add_argument('--LoadCheckPoint', type=int, default=0, help='Load Model from latest Checkpoint from CheckPointsPath?, Default:0')
    Parser.add_argument('--LogsPath', default='Logs/', help='Path to save Logs for Tensorboard, Default=Logs/')

    Args = Parser.parse_args(args=[])
    NumEpochs = Args.NumEpochs
    DivTrain = float(Args.DivTrain)
    MiniBatchSize = Args.MiniBatchSize
    LoadCheckPoint = Args.LoadCheckPoint
    CheckPointPath = Args.CheckPointPath
    LogsPath = Args.LogsPath



    SaveCheckPoint = 100
    ImageSize = [32, 32, 3]
    NumTrainSamples = 50000
    TrainLabels = None
    NumClasses = 10

    # Find Latest Checkpoint File
    if LoadCheckPoint==1:
        LatestFile = FindLatestModel(CheckPointPath)
    else:
        LatestFile = None

    if not os.path.exists(CheckPointPath):
        os.makedirs(CheckPointPath)
        print(f"Created checkpoint directory: {CheckPointPath}")

    # Pretty print stats
    PrettyPrint(NumEpochs, DivTrain, MiniBatchSize, NumTrainSamples, LatestFile)

    # Augmentation + Standardization
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    # Load BOTH Datasets
    TrainSet = torchvision.datasets.CIFAR10(root='./data', train=True,
                                            download=True, transform=transform_train)
    TestSet = torchvision.datasets.CIFAR10(root='./data', train=False,
                                           download=True, transform=transform_test)

    # Pass TestSet to TrainOperation
    TrainOperation(TrainLabels, NumTrainSamples, ImageSize,
                NumEpochs, MiniBatchSize, SaveCheckPoint, CheckPointPath,
                DivTrain, LatestFile, TrainSet, TestSet, LogsPath)

if __name__ == '__main__':
    main()