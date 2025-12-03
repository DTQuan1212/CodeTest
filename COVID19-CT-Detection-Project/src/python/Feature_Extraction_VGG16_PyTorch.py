#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Aug  7 22:43:03 2020

@author: eduardosoares
"""

import torch
import torchvision.models as models
from torchvision.models import VGG16_Weights
import torch.nn as nn
from torch.autograd import Variable
from torchvision import transforms
from PIL import Image
import numpy as np
import os
import pandas as pd

# Class definition for Feature extraction 
class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        VGG = models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)  # Load pretrained VGG16 with weights
        self.feature = VGG.features  # Extract features based on VGG weights
        self.classifier = nn.Sequential(*list(VGG.classifier.children())[:-3])  # Fully Connected Layer (until fc2)
        pretrained_dict = VGG.state_dict()
        model_dict = self.classifier.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        model_dict.update(pretrained_dict)
        self.classifier.load_state_dict(model_dict)

    def forward(self, x):
        output = self.feature(x)
        output = output.view(output.size(0), -1)
        output = self.classifier(output)
        return output

model = Encoder()
model.eval()  # Set model to evaluation mode

def extractor(img_path, net):
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),  # VGG-16 takes 224x224 images as input, so we resize all of them
        transforms.ToTensor()]
    )

    try:
        img = Image.open(img_path).convert('RGB')  # Ensure image is in RGB format
        img = transform(img)
    except Exception as e:
        print(f"Error loading image {img_path}: {str(e)}")
        return None

    x = Variable(torch.unsqueeze(img, dim=0).float(), requires_grad=False)

    y = net(x).cpu()
    y = torch.squeeze(y)
    y = y.data.numpy()

    return y

# Define the data directory where the images are stored
data_dir = r'D:\MANG_NORON\Project\COVID19-CT-Detection-Project\data\raw'

# Define the output directory for processed data
output_dir = r'D:\MANG_NORON\Project\COVID19-CT-Detection-Project\data\processed'
# Create the output directory if it doesn't exist
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Load list of directories and classes
try:
    contents = os.listdir(data_dir)
    print("Contents of data_dir:", contents)
    classes = [each for each in contents if os.path.isdir(os.path.join(data_dir, each))]
    print("Classes found:", classes)
    if not classes:
        raise ValueError("No classes found in the data_dir directory.")
except Exception as e:
    print(f"Error accessing data_dir {data_dir}: {str(e)}")
    exit()

# Initialize lists
images = []
batch = []
labels = []
j = 0

# Loop through the folders (classes)
for each in classes:
    print(f"Starting {each} images")
    class_path = os.path.join(data_dir, each)  # Correct path for each class
    try:
        files = os.listdir(class_path)
        print(f"Directory {each} contains {len(files)} files.")
        for ii, file in enumerate(files, 1):
            img_path = os.path.join(class_path, file)
            print(f"Processing image {ii}: {img_path}")
            features = extractor(img_path, model)  # Extract features using the VGG-16 structure
            if features is not None:
                batch.append(features)
                images.append(file)
                labels.append(str(j))
                print(f"Finished image {ii}")
            else:
                print(f"Skipping image {ii} due to error.")
    except Exception as e:
        print(f"Error accessing directory {class_path}: {str(e)}")
        continue
    j += 1  # Class iterator

# Convert to numpy arrays
np_batch = np.array(batch)
np_labels = np.array(labels)
np_images = np.array(images)

print("Shape of np_batch:", np_batch.shape)
print("Shape of np_labels:", np_labels.shape)
print("Shape of np_images:", np_images.shape)

if np_batch.size == 0:
    raise ValueError("No features extracted. Please check the images in the directories.")

np_labels_T = np_labels.reshape(-1, 1)
np_images_T = np_images.reshape(-1, 1)
print("np_labels_T:\n", np_labels_T)

np_images_labels = np.hstack((np_images_T, np_labels_T))
print("np_images_labels:\n", np_images_labels)

# Split the data into training and test sets
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    np_batch, np_images_labels, test_size=0.3, random_state=0
)

# Convert data to Pandas DataFrame to save as .csv
data_df_X_train = pd.DataFrame(X_train)
data_df_y_train = pd.DataFrame(y_train)
data_df_X_test = pd.DataFrame(X_test)
data_df_y_test = pd.DataFrame(y_test)

print("X_train DataFrame:\n", data_df_X_train)

# Save files as .csv in the processed directory
data_df_X_train.to_csv(os.path.join(output_dir, 'data_df_X_train_covid.csv'), header=False, index=False)
data_df_y_train.to_csv(os.path.join(output_dir, 'data_df_y_train_covid.csv'), header=False, index=False)
data_df_X_test.to_csv(os.path.join(output_dir, 'data_df_X_test_covid.csv'), header=False, index=False)
data_df_y_test.to_csv(os.path.join(output_dir, 'data_df_y_test_covid.csv'), header=False, index=False)

print(f"Completed saving CSV files in {output_dir}!")