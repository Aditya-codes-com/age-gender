# model.py
import tensorflow as tf
from tensorflow.keras import layers, models

def conv_block(x, filters):
    x = layers.Conv2D(filters, (3,3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((2,2))(x)
    return x

def build_model(input_shape=(96,96,3)):
    inputs = layers.Input(shape=input_shape)
    x = conv_block(inputs, 32)
    x = conv_block(x, 64)
    x = conv_block(x, 128)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)

    gender_out = layers.Dense(1, activation="sigmoid", name="gender")(x)  # 0..1
    age_out = layers.Dense(1, activation="linear", name="age")(x)        # regression

    model = models.Model(inputs=inputs, outputs=[gender_out, age_out])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss={"gender":"binary_crossentropy", "age":"mse"},
        metrics={"gender":"accuracy", "age":"mae"},
        loss_weights={"gender":1.0, "age":0.5}
    )
    return model
