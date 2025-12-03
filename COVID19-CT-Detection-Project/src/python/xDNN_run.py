#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Please cite:
Angelov, P., & Soares, E. (2020). Towards explainable deep neural networks (xDNN). Neural Networks.
"""

import pandas as pd
import numpy as np
from xDNN_class import xDNN
from numpy import genfromtxt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, cohen_kappa_score, confusion_matrix
import time

# Define absolute file paths
X_train_file_path = r'D:\MANG_NORON\Project\COVID19-CT-Detection-Project\data\processed\data_df_X_train_lite.csv'
X_test_file_path = r'D:\MANG_NORON\Project\COVID19-CT-Detection-Project\data\processed\data_df_X_test_lite.csv'
y_train_file_path = r'D:\MANG_NORON\Project\COVID19-CT-Detection-Project\data\processed\data_df_y_train_lite.csv'
y_test_file_path = r'D:\MANG_NORON\Project\COVID19-CT-Detection-Project\data\processed\data_df_y_test_lite.csv'

# Load data
try:
    X_train = genfromtxt(X_train_file_path, delimiter=',')
    X_test = genfromtxt(X_test_file_path, delimiter=',')
    y_train = pd.read_csv(y_train_file_path, delimiter=';', header=None).values
    y_test = pd.read_csv(y_test_file_path, delimiter=';', header=None).values
    print("Data loaded successfully!")
except FileNotFoundError as e:
    print(f"Error: {e}")
    print("Please ensure the files exist in the processed directory.")
    exit(1)
except Exception as e:
    print(f"Error loading data: {e}")
    exit(1)

# Ensure data is 2D
if X_train.ndim == 1:
    X_train = X_train.reshape(-1, 1)
if X_test.ndim == 1:
    X_test = X_test.reshape(-1, 1)

# Check for NaN or infinite values
if np.any(np.isnan(X_train)) or np.any(np.isinf(X_train)):
    print("Error: X_train contains NaN or infinite values.")
    exit(1)
if np.any(np.isnan(X_test)) or np.any(np.isinf(X_test)):
    print("Error: X_test contains NaN or infinite values.")
    exit(1)

# Print the shape of the data
print("###################### Data Loaded ######################")
print("Data Shape:")
print("X train: ", X_train.shape)
print("Y train: ", y_train.shape)
print("X test: ", X_test.shape)
print("Y test: ", y_test.shape)

# Extract labels and images from y_train and y_test
y_train_labels = y_train[:, 1].astype(int)
y_train_images = y_train[:, 0]
y_test_labels = y_test[:, 1].astype(int)
y_test_images = y_test[:, 0]

# Validate labels
if np.any(y_train_labels < 0) or np.any(y_test_labels < 0):
    print("Error: Negative labels detected.")
    exit(1)

# Debug print to verify
print("y_train_labels:\n", y_train_labels)
print("y_train_images:\n", y_train_images)
print("y_test_labels:\n", y_test_labels)
print("y_test_images:\n", y_test_images)

# Calculate number of classes
CL = len(np.unique(y_train_labels))
print("Number of classes (CL):", CL)

# Model Learning
Input1 = {
    'Images': y_train_images,
    'Features': X_train,
    'Labels': y_train_labels
}

Mode1 = 'Learning'

start = time.time()
Output1 = xDNN(Input1, Mode1)
end = time.time()

print("###################### Model Trained ####################")
print("Time: ", round(end - start, 2), "seconds")

# Validation mode
Input2 = {
    'xDNNParms': Output1['xDNNParms'],
    'Images': y_test_images,
    'Features': X_test,
    'Labels': y_test_labels
}

print("Preparing for Validation...")
print("xDNNParms keys:", Input2['xDNNParms'].keys())

startValidation = time.time()
Mode2 = 'Validation'
Output2 = xDNN(Input2, Mode2)
endValidation = time.time()

print("###################### Results ##########################")

# Elapsed Time
print("Time: ", round(endValidation - startValidation, 2), "seconds")
# Accuracy
accuracy = accuracy_score(y_test_labels, Output2['EstLabs'])
print('Accuracy: %f' % accuracy)
# Precision
precision = precision_score(y_test_labels, Output2['EstLabs'], average='micro')
print('Precision: %f' % precision)
# Recall
recall = recall_score(y_test_labels, Output2['EstLabs'], average='micro')
print('Recall: %f' % recall)
# F1 score
f1 = f1_score(y_test_labels, Output2['EstLabs'], average='micro')
print('F1 score: %f' % f1)
# Kappa
kappa = cohen_kappa_score(y_test_labels, Output2['EstLabs'])
print('Cohens kappa: %f' % kappa)
# Confusion matrix
matrix = confusion_matrix(y_test_labels, Output2['EstLabs'])
print("Confusion Matrix:\n", matrix)