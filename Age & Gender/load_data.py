# load_data.py
import numpy as np
from sklearn.model_selection import train_test_split

data = np.load("utk_96_clahe.npz")
X, y_age, y_gender = data["X"], data["y_age"], data["y_gender"]

# split 80\20
X_train, X_val, y_age_train, y_age_val, y_gender_train, y_gender_val = train_test_split(
    X, y_age, y_gender, test_size=0.2, random_state=42)


print(X_train.shape, X_val.shape)
