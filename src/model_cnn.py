import numpy as np
import tensorflow as tf
from keras import Sequential
from keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    Input,
    MaxPooling2D,
)

np.random.seed(42)
tf.random.set_seed(42)


def build_cnn_feature_extractor(input_shape=(224, 224, 3)) -> Sequential:
    """CNN Feature Extractor for Diabetic Retinopathy Images."""
    model = Sequential(name="DR_CNN_Feature_Extractor")
    model.add(Input(shape=input_shape, name="input_layer"))
    
    # Block 1
    model.add(Conv2D(32, (3, 3), activation="relu", padding="same", name="conv_1"))
    model.add(MaxPooling2D((2, 2), strides=2, name="maxpool_1"))
    
    # Block 2
    model.add(Conv2D(64, (3, 3), activation="relu", padding="same", name="conv_2"))
    model.add(MaxPooling2D((2, 2), strides=2, name="maxpool_2"))
    
    # Block 3
    model.add(Conv2D(128, (3, 3), activation="relu", padding="same", name="conv_3"))
    model.add(MaxPooling2D((2, 2), strides=2, name="maxpool_3"))
    
    model.add(BatchNormalization(name="batchnorm"))
    model.add(Flatten(name="flatten"))
    
    # Dense Feature Layer
    model.add(Dense(256, activation="relu", name="feature_dense"))
    model.add(Dropout(0.5, name="dropout"))
    
    return model


if __name__ == "__main__":
    model = build_cnn_feature_extractor()
    model.summary()
    
    print(f"\nOutput Feature Dimensions: {model.output_shape[-1]}")



