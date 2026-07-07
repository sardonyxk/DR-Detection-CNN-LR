import argparse
import os
import sys
import warnings
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")

from model_cnn import build_cnn_feature_extractor
from classifier_lr import train_lr, predict_lr, save_lr
from evaluate import evaluate_model, plot_confusion_matrix

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

TARGET_SIZE = (224, 224)
INPUT_SHAPE = (224, 224, 3)
SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp"}

CLASS_MAP = {
    "No_DR": 0,
    "Mild": 1,
    "Moderate": 2,
    "Severe": 3,
    "Proliferative_DR": 4,
}


def load_dataset(data_dir: str) -> tuple[list[Path], np.ndarray]:
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Missing processed data track directory: {root.resolve()}")

    image_paths, labels = [], []
    print(f"\nParsing assets from dataset split directory: {root.resolve()}")

    for class_name, label in CLASS_MAP.items():
        class_dir = root / class_name
        if not class_dir.is_dir():
            continue
        files = [f for f in class_dir.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED]
        print(f"  {class_name:<22} : {len(files)} tracks discovered")
        
        for fpath in files:
            image_paths.append(fpath)
            labels.append(label)

    if not image_paths:
        raise RuntimeError("Dataset target vectors are completely empty.")
        
    return image_paths, np.array(labels, dtype=np.int32)


def split_dataset(image_paths: list, labels: np.ndarray, val_size=0.15, test_size=0.15) -> tuple:
    train_paths, temp_paths, y_train, y_temp = train_test_split(
        image_paths, labels, test_size=(val_size + test_size), stratify=labels, random_state=RANDOM_SEED, shuffle=True
    )
    val_ratio = val_size / (val_size + test_size)
    val_paths, test_paths, y_val, y_test = train_test_split(
        temp_paths, y_temp, test_size=(1.0 - val_ratio), stratify=y_temp, random_state=RANDOM_SEED, shuffle=True
    )
    return train_paths, val_paths, test_paths, y_train, y_val, y_test


def _make_tf_dataset(paths: list, labels: np.ndarray, batch_size: int, shuffle: bool = False) -> tf.data.Dataset:
    str_paths = [str(p) for p in paths]

    def _load_and_preprocess(path, label):
        raw = tf.io.read_file(path)
        # Using decode_jpeg as a safer fallback to handle both JPEG and PNG files smoothly
        image = tf.image.decode_jpeg(raw, channels=3)
        image = tf.image.resize(image, TARGET_SIZE)
        return tf.cast(image, tf.float32) / 255.0, label

    ds = tf.data.Dataset.from_tensor_slices((str_paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=1000, seed=RANDOM_SEED)
    return ds.map(_load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)


def train_cnn(train_paths: list, y_train: np.ndarray, val_paths: list, y_val: np.ndarray, batch_size: int, epochs: int = 20) -> tf.keras.Model:
    print(f"\nTraining base CNN Feature Extractor Network pipeline for {epochs} epochs...")
    train_ds = _make_tf_dataset(train_paths, y_train, batch_size, shuffle=True)
    val_ds = _make_tf_dataset(val_paths, y_val, batch_size, shuffle=False)

    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    weight_dict = dict(enumerate(class_weights))

    cnn = build_cnn_feature_extractor(input_shape=INPUT_SHAPE)
    model = tf.keras.Sequential([cnn, tf.keras.layers.Dense(5, activation='softmax')])
    
    # Lowered learning rate from 1e-4 to 3e-5 for stability
    model.compile(optimizer=tf.keras.optimizers.Adam(3e-5), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    # Setting up the callbacks to save the best weights and handle early stopping
    checkpoint_path = os.path.join("saved_model", "cnn_checkpoint.keras")
    os.makedirs("saved_model", exist_ok=True)
    
    checkpoint = ModelCheckpoint(checkpoint_path, save_best_only=True, monitor='val_loss')
    early_stop = EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True, verbose=1)
    
    model.fit(
        train_ds, 
        validation_data=val_ds, 
        epochs=epochs, 
        class_weight=weight_dict, 
        callbacks=[checkpoint, early_stop],
        verbose=1
    )
    
    return cnn


def _extract_split(cnn: tf.keras.Model, paths: list, labels: np.ndarray, batch_size: int, split_name: str = "") -> tuple[np.ndarray, np.ndarray]:
    """Optimized feature extraction loop using high performance tf.data structures."""
    print(f"  Running feature processing loop extraction layer for data tier [{split_name}]...")
    ds = _make_tf_dataset(paths, labels, batch_size, shuffle=False)
    features = cnn.predict(ds, verbose=1)
    return features, labels


def main():
    parser = argparse.ArgumentParser(description="DR Training Pipeline Execution Interface Layer")
    parser.add_argument("--data_dir", type=str, default="Processed_Dataset")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--model_dir", type=str, default="saved_model")
    args = parser.parse_args()

    Path(args.model_dir).mkdir(parents=True, exist_ok=True)

    paths, labels = load_dataset(args.data_dir)
    train_p, val_p, test_p, y_train, y_val, y_test = split_dataset(paths, labels)

    cnn_model = train_cnn(train_p, y_train, val_p, y_val, args.batch_size, args.epochs)

    print("\nStarting downstream classification parsing feature steps...")
    X_train, _ = _extract_split(cnn_model, train_p, y_train, args.batch_size, "TRAIN")
    X_test, _ = _extract_split(cnn_model, test_p, y_test, args.batch_size, "TEST")

    print("\nTraining final multinomial top head Logistic Regression layer...")
    lr_classifier = train_lr(X_train, y_train)

    y_pred = predict_lr(lr_classifier, X_test)
    metrics = evaluate_model(y_test, y_pred)

    # Save visual metrics plot artifacts cleanly into the configured model folder
    plot_confusion_matrix(
        cm=metrics["confusion_matrix"], 
        title="DR Severity Grading - Confusion Matrix",
        output_dir=args.model_dir,
        filename="dr_confusion_matrix.png"
    )

    save_lr(lr_classifier, os.path.join(args.model_dir, "logistic_classifier.joblib"))
    cnn_model.save(os.path.join(args.model_dir, "cnn_feature_extractor.keras"))
    print("[SUCCESS] Production pipeline elements saved safely to model directory assets.")


if __name__ == "__main__":
    main()