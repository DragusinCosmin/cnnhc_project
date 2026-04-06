import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

def load_data(dataset_path, img_size=(20,32)):
    X = []
    y = []
    class_names = sorted(os.listdir(dataset_path))

    for label, class_name in enumerate(class_names):
        class_path = os.path.join(dataset_path, class_name)

        if not os.path.isdir(class_path):
            continue

        for file in os.listdir(class_path):
            img_path = os.path.join(class_path, file)

            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            img = cv2.resize(img, img_size)
            img = img / 255.0

            X.append(img)
            y.append(label)

    X = np.array(X)
    y = np.array(y)

    X = X.reshape(-1, img_size[0], img_size[1], 1)

    return train_test_split(X, y, test_size=0.2, random_state=42), class_names