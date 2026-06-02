import os
import glob
import cv2
import numpy as np
from sklearn.decomposition import PCA
import joblib


def get_dataset_paths():
	script_dir = os.path.dirname(os.path.abspath(__file__))
	base_dir = os.path.abspath(os.path.join(script_dir, os.pardir))
	real_dir = os.path.join(base_dir, 'dataset', 'real')
	fake_dir = os.path.join(base_dir, 'dataset', 'fake')
	models_dir = os.path.join(base_dir, 'models')
	os.makedirs(models_dir, exist_ok=True)
	return real_dir, fake_dir, models_dir


def extract_features_from_image(path, size=(128, 128)):
	img = cv2.imread(path)
	if img is None:
		return None
	img = cv2.resize(img, size)
	# Average color (B, G, R)
	avg_color = img.mean(axis=(0, 1))
	# Grayscale
	gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
	# Edge score using Sobel
	sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
	sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
	edge_mag = np.sqrt(sobelx ** 2 + sobely ** 2)
	edge_score = float(np.mean(edge_mag))
	# Texture score using standard deviation of grayscale
	texture_score = float(np.std(gray))
	features = np.concatenate([avg_color, [edge_score, texture_score]]).astype(float)
	return features


def gather_features_and_labels(real_dir, fake_dir, exts=None):
	if exts is None:
		exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
	X = []
	y = []

	def iter_images(folder, label):
		for ext in exts:
			pattern = os.path.join(folder, f'*{ext}')
			for p in glob.glob(pattern):
				yield p, label

	for path, label in iter_images(real_dir, 0):
		feats = extract_features_from_image(path)
		if feats is not None:
			X.append(feats)
			y.append(label)

	for path, label in iter_images(fake_dir, 1):
		feats = extract_features_from_image(path)
		if feats is not None:
			X.append(feats)
			y.append(label)

	if len(X) == 0:
		raise RuntimeError('No images were processed. Check dataset paths.')

	X = np.vstack(X)
	y = np.array(y, dtype=int)
	return X, y


def main():
	real_dir, fake_dir, models_dir = get_dataset_paths()
	X, y = gather_features_and_labels(real_dir, fake_dir)
	n_samples = X.shape[0]
	n_components = min(3, X.shape[1], n_samples)
	pca = PCA(n_components=n_components)
	X_pca = pca.fit_transform(X)

	np.save(os.path.join(models_dir, 'X.npy'), X_pca)
	np.save(os.path.join(models_dir, 'y.npy'), y)
	joblib.dump(pca, os.path.join(models_dir, 'pca.joblib'))

	print(f'Processed {n_samples} images.')
	print(f'Saved X shape: {X_pca.shape} to {os.path.join(models_dir, "X.npy")}')
	print(f'Saved y shape: {y.shape} to {os.path.join(models_dir, "y.npy")}')
	print(f'Saved PCA to {os.path.join(models_dir, "pca.joblib")}')


if __name__ == '__main__':
	main()

