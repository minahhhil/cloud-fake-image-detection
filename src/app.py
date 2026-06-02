import os
import io
import cv2
import numpy as np
from flask import Flask, request, jsonify
import joblib


def load_resources():
	script_dir = os.path.dirname(os.path.abspath(__file__))
	base_dir = os.path.abspath(os.path.join(script_dir, os.pardir))
	models_dir = os.path.join(base_dir, 'models')
	pca_path = os.path.join(models_dir, 'pca.joblib')
	best_model_path = os.path.join(models_dir, 'best_model.joblib')
	if not os.path.exists(pca_path) or not os.path.exists(best_model_path):
		raise FileNotFoundError('Required model files not found in models/')
	pca = joblib.load(pca_path)
	model = joblib.load(best_model_path)
	return pca, model


def extract_features_from_bytes(image_bytes, size=(128, 128)):
	data = np.frombuffer(image_bytes, dtype=np.uint8)
	img = cv2.imdecode(data, cv2.IMREAD_COLOR)
	if img is None:
		return None
	img = cv2.resize(img, size)
	avg_color = img.mean(axis=(0, 1))
	gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
	sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
	sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
	edge_mag = np.sqrt(sobelx ** 2 + sobely ** 2)
	edge_score = float(np.mean(edge_mag))
	texture_score = float(np.std(gray))
	features = np.concatenate([avg_color, [edge_score, texture_score]]).astype(float)
	return features


app = Flask(__name__)
PCA, MODEL = load_resources()


@app.route('/predict', methods=['POST'])
def predict():
	if 'file' not in request.files:
		return jsonify({'error': 'No file part in the request'}), 400
	file = request.files['file']
	if file.filename == '':
		return jsonify({'error': 'No selected file'}), 400
	image_bytes = file.read()
	feats = extract_features_from_bytes(image_bytes)
	if feats is None:
		return jsonify({'error': 'Unable to read image'}), 400
	feats = feats.reshape(1, -1)
	feats_pca = PCA.transform(feats)
	pred = MODEL.predict(feats_pca)[0]
	label = 'Real' if int(pred) == 0 else 'Fake'
	return jsonify({'prediction': label})


if __name__ == '__main__':
	app.run(host='0.0.0.0', port=5000)

