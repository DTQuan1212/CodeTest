#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
from tensorflow import keras
from tensorflow.keras.applications.vgg16 import VGG16
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.models import Model
import numpy as np
from sklearn.model_selection import train_test_split
import pandas as pd

# Define the data directory
data_dir = r'D:\MANG_NORON\Project\COVID19-CT-Detection-Project\data\raw'

# Load VGG16 model
model = VGG16(weights='imagenet', include_top=True)
layer_name = 'fc2'
intermediate_layer_model = keras.Model(inputs=model.input, outputs=model.get_layer(layer_name).output)
intermediate_layer_model.summary()

# Load list of directories and classes
try:
    contents = os.listdir(data_dir)
    print("Contents of data_dir:", contents)
    classes = [each for each in contents if os.path.isdir(os.path.join(data_dir, each))]
    print("Classes found:", classes)
    if not classes:
        raise ValueError("No classes found in the data_dir directory.")
except Exception as e:
    print(f"Error: {str(e)}")
    exit()

# Initialize lists
batch = []
labels = []
j = 0

# Iterate through classes
for each in classes:
    print(f"Processing class {each}")
    class_path = os.path.join(data_dir, each)
    try:
        files = os.listdir(class_path)
        print(f"Directory {each} contains {len(files)} files.")
        for ii, file in enumerate(files, 1):
            try:
                img_path = os.path.join(class_path, file)
                print(f"Loading image {ii}: {img_path}")
                img = image.load_img(img_path, target_size=(224, 224))
                x = image.img_to_array(img)
                x = np.expand_dims(x, axis=0)
                x = preprocess_input(x)
                features = intermediate_layer_model.predict(x)
                batch.append(features[0])
                labels.append(f"{file};{j}")
                print(f"Completed image {ii}")
            except Exception as e:
                print(f"Error processing image {img_path}: {str(e)}")
                continue
    except Exception as e:
        print(f"Error accessing directory {class_path}: {str(e)}")
        continue
    j += 1

# Convert to numpy arrays
np_batch = np.array(batch)
np_labels = np.array(labels)
print("Shape of np_batch:", np_batch.shape)
print("Shape of np_labels:", np_labels.shape)
if np_batch.size == 0:
    raise ValueError("No data to split. Please check the images in the directory.")

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(np_batch, np_labels, test_size=0.4, random_state=0)
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

# Convert to DataFrame and save as CSV
data_df_X_train = pd.DataFrame(X_train)
data_df_y_train = pd.DataFrame(y_train)
data_df_X_test = pd.DataFrame(X_test)
data_df_y_test = pd.DataFrame(y_test)

data_df_X_train.to_csv('data_df_X_train_lite.csv', header=False, index=False)
data_df_y_train.to_csv('data_df_y_train_lite.csv', header=False, index=False)
data_df_X_test.to_csv('data_df_X_test_lite.csv', header=False, index=False)
data_df_y_test.to_csv('data_df_y_test_lite.csv', header=False, index=False)

print("Completed saving CSV files!")