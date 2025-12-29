import os 
import argparse
import random
from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt

# Tensorflow/Keras
import tensorflow as tf
import keras
from keras import layers

# Sklearn for metrics and baselines
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

"""
Global config
"""
SEED = 42
DIGIT_CLASSES = [str(i) for i in range(10)]
ARTIFACT_DIR = "artifacts_digits"
BEST_MODEL = os.path.join(ARTIFACT_DIR, "digits_cnn.h5")
FINAL_MODEL = os.path.join(ARTIFACT_DIR, "digits_cnn_final.h5")


"""
Utils
"""

#############################################################################################################
# Function name :       set_seed
# Description :         Sets seed for Python, Numpy, and TensorFlow to ensure reproducibility
# Input :               seed (int) - The random seed value (default: global SEED)
# Output :              None
# Author :              Aayush Musale
# Date :                20/12/2025
#############################################################################################################
def set_seed(seed: int=SEED):
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


#############################################################################################################
# Function name :       ensure_dir
# Description :         Checks if a directory exists, and creates it if it does not
# Input :               path (str) - The directory path to check/create
# Output :              None
# Author :              Aayush Musale
# Date :                20/12/2025
#############################################################################################################
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


#############################################################################################################
# Function name :       plot_training_curves
# Description :         Generates and saves plots for Training/Validation Accuracy and Loss over epochs
# Input :               history (History) - The Keras history object containing training metrics
#                       out_dir (str) - Directory to save the output images
# Output :              None (Saves .png files to disk)
# Author :              Aayush Musale
# Date :                20/12/2025
#############################################################################################################
def plot_training_curves(history, out_dir = ARTIFACT_DIR):
    ensure_dir(out_dir)

    # Accuracy
    plt.figure(figsize=(7, 5))
    plt.plot(history.history['accuracy'], label = "train_acc")
    plt.plot(history.history["val_accuracy"], label = "val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "acc_curve.png"))
    plt.close()

    # Loss
    plt.figure(figsize=(7,5))
    plt.plot(history.history["loss"], label="train_loss")
    plt.plot(history.history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "loss_curve.png"))
    plt.close()


#############################################################################################################
# Function name :       __annotate_confmat
# Description :         Helper function to add text annotations (counts/percentages) inside the confusion matrix heatmap
# Input :               ax (matplotlib.axes) - The plot axes
#                       cm (numpy.ndarray) - The confusion matrix data
#                       fmt (str) - Format string for the text
# Output :              None
# Author :              Aayush Musale
# Date :                20/12/2025
#############################################################################################################
def __annotate_confmat(ax, cm, fmt="{:.2f}"):
    n, m = cm.shape
    thresh = cm.max() / 2.0
    for i in range(n):
        for j in range(m):
            val = cm[i, j]
            color = "white" if val > thresh else "black"
            txt = f"{val:.2f}" if isinstance(val, float) else f"{val:d}"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=8)


#############################################################################################################
# Function name :       plot_confusion_matrix
# Description :         Calculates and plots the confusion matrix as a heatmap
# Input :               y_true (array) - Ground truth labels
#                       y_pred (array) - Predicted labels
#                       out_dir (str) - Directory to save the plot
#                       normalize (bool) - Whether to normalize the matrix values (default: True)
# Output :              None (Saves .png file to disk)
# Author :              Aayush Musale
# Date :                20/12/2025
#############################################################################################################
def plot_confusion_matrix(y_true, y_pred, out_dir=ARTIFACT_DIR, normalize=True):
    ensure_dir(out_dir)
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize = (8.5, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks = np.arange(len(DIGIT_CLASSES)),
        yticks = np.arange(len(DIGIT_CLASSES)),
        xticklabels = DIGIT_CLASSES,
        yticklabels = DIGIT_CLASSES,
        ylabel = "True label",
        xlabel = "Predicted label",
        title = "Confusion Matrix(normalized)" if normalize else "Confusion Matrix"
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode="anchor")
    __annotate_confmat(ax, cm)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix.png"))
    plt.close(fig)


#############################################################################################################
# Function name :       save_classification_report
# Description :         Generates and saves a text report showing precision, recall, and f1-score
# Input :               y_true (array) - Ground truth labels
#                       y_pred (array) - Predicted labels
#                       out_dir (str) - Directory to save the report
# Output :              None (Saves .txt file to disk)
# Author :              Aayush Musale
# Date :                20/12/2025
#############################################################################################################
def save_classification_report(y_true, y_pred, out_dir = ARTIFACT_DIR):
    ensure_dir(out_dir)

    report = classification_report(
        y_true, y_pred, target_names=DIGIT_CLASSES, digits=4
    )
    print(report)
    with open(os.path.join(out_dir, "classification_report.txt"), "w") as f:
        f.write(report)


#############################################################################################################
# Function name :       show_misclassification
# Description :         Identifies and plots a grid of images where the model prediction was incorrect
# Input :               x (array) - The image data
#                       y_true (array) - Ground truth labels
#                       y_pred (array) - Predicted labels
#                       limit (int) - Maximum number of misclassifications to display
#                       out_dir (str) - Directory to save the image
# Output :              None (Saves .png file to disk)
# Author :              Aayush Musale
# Date :                20/12/2025
#############################################################################################################
def show_misclassification(x, y_true, y_pred, limit=25, out_dir=ARTIFACT_DIR):
    ensure_dir(out_dir)
    wrong = np.where(y_true != y_pred)[0]
    if len(wrong) == 0:
        print("No misclassifications")
        return
    sel = wrong[:limit]
    cols = 5
    rows = int(np.ceil(len(sel) / cols))
    plt.figure(figsize=(12,2.6*rows))
    for i, idx in enumerate(sel, 1):
        img = x[idx].squeeze()
        plt.subplot(rows, cols, i)
        plt.imshow(img, cmap="gray")
        plt.title(f"T:{DIGIT_CLASSES[y_true[idx]]}\nP:{DIGIT_CLASSES[y_pred[idx]]}", fontsize=9)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "misclassifications.png"))
    plt.close()


#############################################################################################################
# Function name :       save_label_map
# Description :         Saves a mapping of class indices to class names
# Input :               out_dir (str) - Directory to save the map file
# Output :              None (Saves .txt file to disk)
# Author :              Aayush Musale
# Date :                20/12/2025
#############################################################################################################
def save_label_map(out_dir = ARTIFACT_DIR):
    ensure_dir(out_dir)

    with open(os.path.join(out_dir, "label_map.txt"), "w") as f:
        for i, name in enumerate(DIGIT_CLASSES):
            f.write(f"{i}: {name}")


#############################################################################################################
# Function name :       save_summary
# Description :         Saves a summary text file with final accuracy, loss, and generated artifact list
# Input :               test_acc (float) - Final test accuracy
#                       test_loss (float) - Final test loss
#                       epochs (int) - Total number of epochs trained
#                       out_dir (str) - Directory to save the summary
# Output :              None (Saves .txt file to disk)
# Author :              Aayush Musale
# Date :                20/12/2025
#############################################################################################################
def save_summary(test_acc, test_loss, epochs, out_dir=ARTIFACT_DIR):
    ensure_dir(out_dir)
    with open(os.path.join(out_dir, "summary.txt"), "w") as f: 
        f.write(
            "MNIST Digits CNN Summary\n"
            "=============================================\n"
            f"Test Accuracy: {test_acc:.4f}\n"
            f"Test Loss: {test_loss:.4f}\n"
            f"Epochs: {epochs}\n"
            "Artifacts: acc_curve.png, loss_curve.png, confusion_matrix.png\n"
            "           misclassifications.png, classification_report.txt\n"
            "           label_map.txt, digits_cnn.h5, digits_cnn_final.h5\n"
        )


#############################################################################################################
# Function name :       load_data
# Description :         Loads MNIST dataset, splits into Train/Val/Test, and normalizes/reshapes for CNN
# Input :               val_split (float) - Percentage of training data to use for validation
# Output :              Three tuples: ((x_train, y_train), (x_val, y_val), (x_test, y_test))
# Author :              Aayush Musale
# Date :                20/12/2025
#############################################################################################################
def load_data(val_split = 0.1) -> Tuple[Tuple[np.ndarray, np.ndarray],
                                        Tuple[np.ndarray, np.ndarray],
                                        Tuple[np.ndarray, np.ndarray]]:
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train, x_val, y_train, y_val = train_test_split(
        x_train, y_train, test_size=val_split, random_state=SEED, stratify=y_train
    ) 

    # Scale and channel dim
    x_train = (x_train.astype("float32") / 255.0)[..., None]
    x_val = (x_val.astype("float32") / 255.0)[..., None]
    x_test = (x_test.astype("float32") / 255.0)[..., None]
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


#############################################################################################################
# Function name :       load_flattened
# Description :         Loads MNIST dataset and flattens images to 1D vectors for baseline (non-CNN) models
# Input :               None
# Output :              Four arrays: x_train, y_train, x_test, y_test (flattened and normalized)
# Author :              Aayush Musale
# Date :                20/12/2025
#############################################################################################################
def load_flattened():
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = x_train.reshape(len(x_train), -1).astype("float32") / 255.0
    x_test = x_test.reshape(len(x_test), -1).astype("float32") / 255.0
    return x_train, y_train, x_test, y_test


#############################################################################################################
# Function name :       build_cnn
# Description :         Constructs and compiles the Convolutional Neural Network architecture
# Input :               lr (float) - Learning rate for the Adam optimizer
# Output :              model (keras.Model) - The compiled Keras model ready for training
# Author :              Aayush Musale
# Date :                20/12/2025
#############################################################################################################
def build_cnn(lr=1e-3) -> keras.Model:
    data_augmentation = keras.Sequential(
        [
        layers.RandomTranslation(0.05, 0.05, fill_mode="nearest"),
        layers.RandomRotation(0.05, fill_mode="nearest"),
        layers.RandomZoom(0.05, 0.05, fill_mode="nearest"),
        ],
        name="augmentation",
    )

    inputs = keras.Input(shape=(28, 28, 1))
    x = data_augmentation(inputs)

    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(32,3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.40)(x)

    outputs = layers.Dense(10, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="digits_cnn")
    opt = keras.optimizers.Adam(learning_rate=lr)
    model.compile(optimizer=opt, loss="sparse_categorical_crossentropy", metrics= ['accuracy'])
    return model



#############################################################################################################
# Train/Evaluate
#############################################################################################################


#############################################################################################################
# Function name :       train_and_evaluate
# Description :         Orchestrates the full training pipeline: loads data, builds model, trains, and evaluates
# Input :               batch_size (int) - Size of batches for training
#                       epochs (int) - Number of training epochs
#                       lr (float) - Learning rate
# Output :              None (Saves artifacts and model to disk)
# Author :              Aayush Musale
# Date :                20/12/2025
#############################################################################################################
def train_and_evaluate(batch_size=128, epochs=10, lr=1e-3):
    ensure_dir(ARTIFACT_DIR)
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_data(val_split=0.1)
    model = build_cnn(lr=lr)
    model.summary()

    callbacks = [
        keras.callbacks.ModelCheckpoint(BEST_MODEL, monitor="val_accuracy", save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True, monitor="val_loss"),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2, min_lr=1e-5, verbose=1),
    ]

    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        batch_size=batch_size,
        epochs=epochs,
        callbacks=callbacks,
        verbose=2
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"[TEST] loss: {test_loss:.4f} | acc: {test_acc:.4f}")

    model.save(FINAL_MODEL)

    # Metrics & artificats
    plot_training_curves(history, ARTIFACT_DIR)
    y_pred = model.predict(x_test, batch_size=256).argmax(axis=1)
    plot_confusion_matrix(y_test, y_pred, ARTIFACT_DIR)
    save_classification_report(y_test, y_pred, ARTIFACT_DIR)
    show_misclassification(x_test, y_test, y_pred, limit=25, out_dir=ARTIFACT_DIR)
    save_label_map(ARTIFACT_DIR)
    save_summary(test_acc, test_loss, len(history.history["loss"]), ARTIFACT_DIR)



#############################################################################################################
# Inference
#############################################################################################################

#############################################################################################################
# Function name :       inference_grid
# Description :         Loads the trained model and performs inference on random test samples, saving a grid image
# Input :               n_samples (int) - Number of random samples to predict
#                       seed (int) - Random seed for sample selection
# Output :              None (Saves inference_grid.png)
# Author :              Aayush Musale
# Date :                20/12/2025
#############################################################################################################
def inference_grid(n_samples = 9, seed = 7):
    if not os.path.exists(BEST_MODEL):
        print(f"Could not find {BEST_MODEL}. Train first with --train")
        return
    (_,_),(x_test, y_test) = keras.datasets.mnist.load_data()
    x_test = (x_test.astype("float32") / 255.0)[..., None]

    model = keras.models.load_model(BEST_MODEL)

    mg = np.random.default_rng(seed)
    idx = mg.choice(len(x_test), size=n_samples, replace=False) 

    imgs = x_test[idx]
    labs = y_test[idx]
    preds = model.predict(imgs, verbose=0).argmax(axis=1)

    cols = int(np.ceil(np.sqrt(n_samples)))
    rows = int(np.ceil(n_samples / cols))
    plt.figure(figsize=(2.8 * cols, 2.8*rows))

    for i in range(n_samples):
        plt.subplot(rows, cols, i+1)
        plt.imshow(imgs[i].squeeze(), cmap="gray")
        plt.title(f"P:{DIGIT_CLASSES[preds[i]]}\nT:{DIGIT_CLASSES[labs[i]]}", fontsize=9)
        plt.axis("off")
    plt.tight_layout()
    ensure_dir(ARTIFACT_DIR)
    out_path = os.path.join(ARTIFACT_DIR, "inference_grid.png")
    plt.savefig(out_path)
    plt.close()
    print("Saved: ", out_path)
    


#############################################################################################################
# Baselines
#############################################################################################################

#############################################################################################################
# Function name :       run_baselines
# Description :         Trains and evaluates classical ML models (LogReg, SVM, RF) for performance comparison
# Input :               None
# Output :              None (Prints accuracy scores to console)
# Author :              Aayush Musale
# Date :                20/12/2025
#############################################################################################################
def run_baselines():
    x_train, y_train, x_test, y_test = load_flattened()

    #  Logistic Regression
    logreg = Pipeline([
        ("scaler", StandardScaler(with_mean=True)),
        ("clf", LogisticRegression(max_iter=200, n_jobs=-1))
    ])
    logreg.fit(x_train, y_train)
    print("LogReg acc: ", accuracy_score(y_test, logreg.predict(x_test)))

    # Linear SVM
    svm = Pipeline([
        ("scaler", StandardScaler(with_mean=True)),
        ("clf", LinearSVC(C=1.0, dual=True, max_iter=5000))
    ])
    svm.fit(x_train, y_train)
    print("LinearSVC acc: ", accuracy_score(y_test, svm.predict(x_test)))

    # Random Forest
    rf = RandomForestClassifier(n_estimators=200, max_depth=None, n_jobs=-1, random_state=SEED)
    rf.fit(x_train, y_train)
    print("RandomForest acc: ", accuracy_score(y_test, rf.predict(x_test)))




#############################################################################################################
# CLI
#############################################################################################################

#############################################################################################################
# Function name :       parse_args
# Description :         Parses command-line arguments for training, inference, and baseline configuration
# Input :               None
# Output :              args (Namespace) - The parsed arguments
# Author :              Aayush Musale
# Date :                20/12/2025
#############################################################################################################
def parse_args():
    p = argparse.ArgumentParser(description="MNIST Digits Classification Case Study")
    p.add_argument("--train", action="store_true", help="Train the CNN and save artifacts")
    p.add_argument("--infer", action="store_true", help="Generate an inference grid using saved model")
    p.add_argument("--samples", type=int, default=9, help="Number of samples for inference grid")
    p.add_argument("--baselines", action="store_true", help="Run classical ML baselines")
    p.add_argument("--epochs", type=int, default=10, help="Epochs for CNN training")
    p.add_argument("--batch", type=int, default=128, help="Batch size for CNN training")
    p.add_argument("--lr", type=float, default=1e-3, help="Learning rate for Adam")
    return p.parse_args()




#############################################################################################################
# Entry point
#############################################################################################################

#############################################################################################################
# Function name :       main
# Description :         Main entry point of the script; handles argument parsing and executes chosen mode
# Input :               None
# Output :              None
# Author :              Aayush Musale
# Date :                20/12/2025
#############################################################################################################
def main():
    set_seed(SEED)
    ensure_dir(ARTIFACT_DIR)
    args = parse_args()

    did_anything = False
    if args.train:
        train_and_evaluate(batch_size=args.batch, epochs=args.epochs, lr=args.lr)
        did_anything = True
    if args.infer:
        inference_grid(n_samples=args.samples)
        did_anything = True
    if args.baselines:
        run_baselines()
        did_anything = True
    
    if not did_anything:
        print(
            "Nothing to do. Try one of:\n"
            "python digits_classification_case_study.py --train\n"
            "python digits_classification_case_study.py --infer --samples 9\n"
            "python digits_classification_case_study.py --baselines\n"
        )


#############################################################################################################
if __name__ == "__main__":
    main()
#############################################################################################################