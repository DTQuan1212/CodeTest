#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Please cite:
Angelov, P., & Soares, E. (2020). Towards explainable deep neural networks (xDNN). Neural Networks.
"""

###############################################################################
import pandas as pd
from xDNN_class_softmax import *
import numpy as np
from numpy import genfromtxt
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import time
import os
import pickle  # Thêm import pickle để lưu mô hình

# Load the files, including features, images and labels.
X_train_file_path = r'D:\MANG_NORON\Project\COVID19-CT-Detection-Project\src\python\data_df_X_train_lite.csv'
y_train_file_path = r'D:\MANG_NORON\Project\COVID19-CT-Detection-Project\src\python\data_df_y_train_lite.csv'
X_test_file_path = r'D:\MANG_NORON\Project\COVID19-CT-Detection-Project\src\python\data_df_X_test_lite.csv'
y_test_file_path = r'D:\MANG_NORON\Project\COVID19-CT-Detection-Project\src\python\data_df_y_test_lite.csv'

# Load data
try:
    X_train = genfromtxt(X_train_file_path, delimiter=',')
    y_train = pd.read_csv(y_train_file_path, delimiter=';', header=None)
    X_test = genfromtxt(X_test_file_path, delimiter=',')
    y_test = pd.read_csv(y_test_file_path, delimiter=';', header=None)
    print("Data loaded successfully!")
except FileNotFoundError as e:
    print(f"Error: File not found - {e}")
    print("Please run Feature_Extraction_VGG16.py to generate the CSV files in the src/python directory.")
    exit(1)
except Exception as e:
    print(f"Error loading data: {e}")
    exit(1)

# Normalize features using MinMaxScaler
scaler_train = MinMaxScaler()
scaler_train.fit(X_train)
X_train = scaler_train.transform(X_train)

scaler_test = MinMaxScaler()
scaler_test.fit(X_test)
X_test = scaler_test.transform(X_test)

# Print the shape of the data
print("###################### Data Loaded ######################")
print("Data Shape:   ")
print("X train: ", X_train.shape)
print("Y train: ", y_train.shape)
print("X test: ", X_test.shape)
print("Y test: ", y_test.shape)

pd_y_train_labels = y_train[1].astype(int)  # Column 1 contains labels
pd_y_train_images = y_train[0]              # Column 0 contains image names

pd_y_test_labels = y_test[1].astype(int)    # Column 1 contains labels
pd_y_test_images = y_test[0]                # Column 0 contains image names

# Convert Pandas to Numpy
y_train_labels = pd_y_train_labels.to_numpy()
y_train_images = pd_y_train_images.to_numpy()

y_test_labels = pd_y_test_labels.to_numpy()
y_test_images = pd_y_test_images.to_numpy()

# Model Learning
Input1 = {}
Input1['Images'] = y_train_images
Input1['Features'] = X_train
Input1['Labels'] = y_train_labels

Mode1 = 'Learning'

start = time.time()
Output1 = xDNN(Input1, Mode1)
end = time.time()

print("###################### Model Trained ####################")
print("Time: ", round(end - start, 2), "seconds")

# Lưu tham số mô hình và scaler
with open('xDNN_model_params.pkl', 'wb') as f:
    pickle.dump({'xDNNParms': Output1['xDNNParms']}, f)
print("Model parameters saved to 'xDNN_model_params.pkl'")

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler_train, f)
print("Scaler saved to 'scaler.pkl'")

# Validation mode
Input2 = {}
Input2['xDNNParms'] = Output1['xDNNParms']
Input2['Images'] = y_test_images
Input2['Features'] = X_test
Input2['Labels'] = y_test_labels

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
print("Confusion Matrix: ", matrix)

# Plot ROC Curve
fpr, tpr, _ = roc_curve(y_test_labels, Output2['Scores'][:, 1])
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label='ROC curve (area = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic')
plt.legend(loc="lower right")
os.makedirs('outputs/results', exist_ok=True)
plt.savefig('outputs/results/roc_curve.png')
plt.show()