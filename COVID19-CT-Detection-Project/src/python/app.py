from flask import Flask, request, render_template, jsonify
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing import image
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import keras
from xDNN_class_softmax import xDNN
import os
import pickle

# Khởi tạo Flask app
app = Flask(__name__)

# Load mô hình VGG16 để trích xuất đặc trưng
model = VGG16(weights='imagenet', include_top=True)
layer_name = 'fc2'
intermediate_layer_model = keras.Model(inputs=model.input, outputs=model.get_layer(layer_name).output)

# Hàm trích xuất đặc trưng từ ảnh
def extract_features(img_path):
    try:
        img = image.load_img(img_path, target_size=(224, 224))
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)
        features = intermediate_layer_model.predict(x)
        return features[0]  # Vector 4096 chiều
    except Exception as e:
        print(f"Error processing image: {str(e)}")
        return None

# Tải tham số mô hình xDNN và scaler
try:
    with open('xDNN_model_params.pkl', 'rb') as f:
        xDNN_params = pickle.load(f)['xDNNParms']
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
except FileNotFoundError as e:
    print(f"Error: {e}")
    print("Please run xDNN_run_softmax.py to generate model parameters and scaler.")
    exit(1)

# Route cho trang chính
@app.route('/')
def index():
    return render_template('index.html')

# Route để xử lý ảnh tải lên và dự đoán
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})

    if file:
        # Lưu ảnh tạm thời
        img_path = os.path.join('uploads', file.filename)
        os.makedirs('uploads', exist_ok=True)
        file.save(img_path)

        # Trích xuất đặc trưng
        features = extract_features(img_path)
        if features is None:
            return jsonify({'error': 'Failed to process image'})

        # Chuẩn hóa đặc trưng
        features = features.reshape(1, -1)
        features = scaler.transform(features)

        # Dự đoán bằng xDNN
        Input_new = {
            'xDNNParms': xDNN_params,
            'Images': np.array([file.filename]),
            'Features': features,
            'Labels': np.array([0])  # Nhãn giả, không dùng
        }
        Mode_new = 'Validation'
        Output_new = xDNN(Input_new, Mode_new)

        # Lấy kết quả
        predicted_label = Output_new['EstLabs'][0]
        confidence_scores = Output_new['Scores'][0]
        result = 'COVID' if predicted_label == 0 else 'non-COVID'
        confidence_covid = confidence_scores[0]
        confidence_non_covid = confidence_scores[1]

        # Xóa ảnh tạm thời
        os.remove(img_path)

        return jsonify({
            'prediction': result,
            'confidence_covid': f'{confidence_covid:.4f}',
            'confidence_non_covid': f'{confidence_non_covid:.4f}'
        })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)