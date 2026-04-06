from data_loader import load_data
from train import train_model
from test import test_model
import numpy as np

DATASET_PATH = "dataset"
IMG_SIZE = (20,32)

# load data
(X_train, X_test, y_train, y_test), class_names = load_data(DATASET_PATH, IMG_SIZE)

# train
model = train_model(X_train, y_train, (20,32,1), len(class_names))

# test
test_model(model, X_test, y_test)

X_train = np.random.rand(100,20,32,1)
y_train = np.random.randint(0,5,100)

X_test = np.random.rand(20,20,32,1)
y_test = np.random.randint(0,5,20)

class_names = ["A","B","C","D","E"]