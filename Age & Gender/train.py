# train.py
import numpy as np
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from model import build_model

data = np.load("utk_96_clahe.npz")
X, y_age, y_gender = data["X"], data["y_age"], data["y_gender"]

# split or import the splits created earlier; here using simple split:
from sklearn.model_selection import train_test_split
X_train, X_val, y_age_train, y_age_val, y_gender_train, y_gender_val = train_test_split(
    X, y_age, y_gender, test_size=0.15, random_state=42)

model = build_model((96,96,3))
model.summary()

callbacks = [
    ModelCheckpoint("clahe_age_gender.keras", save_best_only=True, monitor="val_loss"),
    EarlyStopping(patience=8, restore_best_weights=True, monitor="val_loss"),
    ReduceLROnPlateau(factor=0.5, patience=4, min_lr=1e-7, monitor="val_loss")
]

history = model.fit(
    X_train, {"gender": y_gender_train, "age": y_age_train},
    validation_data=(X_val, {"gender": y_gender_val, "age": y_age_val}),
    epochs=40,
    batch_size=64,
    callbacks=callbacks
)