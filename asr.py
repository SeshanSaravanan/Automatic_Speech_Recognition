import os
import random
import logging
import argparse
import yaml
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (
    Input, Conv2D, GRU, Dense, Reshape,
    LayerNormalization, Bidirectional, Normalization, StringLookup
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping


# -----------------------------------------------------------------------------
# Logging Setup
# -----------------------------------------------------------------------------
def setup_logging(log_file: str = "logs/asr.log"):
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


logger = setup_logging()


# -----------------------------------------------------------------------------
# Reproducibility
# -----------------------------------------------------------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    logger.info(f"Random seed set to {seed}")


# -----------------------------------------------------------------------------
# Data utilities
# -----------------------------------------------------------------------------
def extract_dataset(dataset_dir: str):
    """Download and extract LJSpeech dataset if not already present."""
    wav_dir = os.path.join(dataset_dir, "LJSpeech-1.1", "wavs")
    meta_path = os.path.join(dataset_dir, "LJSpeech-1.1", "metadata.csv")

    if not os.path.exists(wav_dir):
        import tarfile
        import urllib.request
        dataset_url = "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2"
        local_tar_path = "LJSpeech-1.1.tar.bz2"
        logger.info("Downloading dataset...")
        urllib.request.urlretrieve(dataset_url, local_tar_path)
        logger.info("Extracting dataset...")
        with tarfile.open(local_tar_path, "r:bz2") as tar:
            tar.extractall(dataset_dir)
        logger.info("Dataset extracted.")
    else:
        logger.info("Dataset already available.")

    return meta_path, wav_dir


def load_transcriptions(metadata_path: str, wav_dir: str):
    """Load file paths and corresponding transcriptions."""
    audio_text = {}
    with open(metadata_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) >= 2:
                audio_id, text = parts[0], parts[1]
                audio_text[audio_id] = text

    filepaths = [os.path.join(wav_dir, f"{fid}.wav") for fid in audio_text.keys()]
    transcriptions = [txt.lower() for txt in audio_text.values()]
    logger.info(f"Loaded {len(filepaths)} samples.")
    return filepaths, transcriptions


def decode_audio(audio_binary: tf.Tensor) -> tf.Tensor:
    audio, _ = tf.audio.decode_wav(audio_binary)
    return tf.squeeze(audio, axis=-1)


def create_vocabulary():
    return [""] + [chr(i) for i in range(97, 123)] + [".", ",", "?", " "]


def get_label(label: tf.Tensor, vocabulary) -> tf.Tensor:
    label_split = tf.strings.unicode_split(label, input_encoding="UTF-8")
    lookup = StringLookup(vocabulary=vocabulary, oov_token="")
    return lookup(label_split)


def get_spec(filepath: tf.Tensor, label: tf.Tensor, frame_length: int, frame_step: int, vocabulary):
    audio_binary = tf.io.read_file(filepath)
    waveform = decode_audio(audio_binary)
    waveform = tf.cast(waveform, tf.float32)
    spectrogram = tf.signal.stft(waveform, frame_length=frame_length, frame_step=frame_step)
    spectrogram = tf.abs(spectrogram)
    label_enc = get_label(label, vocabulary)
    return tf.expand_dims(spectrogram, axis=-1), label_enc


def prepare_dataset(filepaths, transcriptions, vocabulary, batch_size, frame_length, frame_step):
    dataset = tf.data.Dataset.from_tensor_slices((filepaths, transcriptions))
    processed_dataset = (
        dataset.map(lambda f, l: get_spec(f, l, frame_length, frame_step, vocabulary),
                    num_parallel_calls=tf.data.AUTOTUNE)
        .padded_batch(batch_size)
        .prefetch(buffer_size=tf.data.AUTOTUNE)
    )
    total_samples = len(filepaths)
    split_point = int(0.95 * total_samples)
    train_dataset = processed_dataset.take(split_point)
    val_dataset = processed_dataset.skip(split_point)
    return train_dataset, val_dataset


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
def build_model(input_shape, vocabulary_size):
    normalization = Normalization()
    input_spectrogram = Input(input_shape, name="input")

    x = normalization(input_spectrogram)
    x = Conv2D(32, kernel_size=[11, 41], strides=[2, 2],
               padding='same', activation='relu')(x)
    x = LayerNormalization()(x)
    x = Conv2D(64, kernel_size=[11, 21], strides=[1, 2],
               padding='same', activation='relu')(x)
    x = LayerNormalization()(x)
    x = Reshape((-1, x.shape[-2] * x.shape[-1]))(x)

    for _ in range(3):
        x = Bidirectional(GRU(128, return_sequences=True))(x)

    output = Dense(vocabulary_size + 1, activation="softmax")(x)
    model = Model(input_spectrogram, output, name="DeepSpeech_2_Inspired")
    return model


def ctc_loss(y_true, y_pred):
    batch_size = tf.shape(y_pred)[0]
    pred_length = tf.shape(y_pred)[1]
    true_length = tf.shape(y_true)[1]

    pred_length = pred_length * tf.ones([batch_size, 1], dtype=tf.int32)
    true_length = true_length * tf.ones([batch_size, 1], dtype=tf.int32)

    return tf.keras.backend.ctc_batch_cost(y_true, y_pred, pred_length, true_length)


# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------
def train_model(model, train_dataset, val_dataset, checkpoint_path, learning_rate, n_epochs, patience):
    model.compile(
        loss=ctc_loss,
        optimizer=Adam(learning_rate=learning_rate),
    )

    checkpoint_cb = ModelCheckpoint(
        filepath=checkpoint_path,
        save_weights_only=False,
        save_best_only=True,
        monitor='val_loss',
        mode='min',
        verbose=1
    )

    early_stop_cb = EarlyStopping(
        monitor='val_loss',
        patience=patience,
        restore_best_weights=True,
        verbose=1
    )

    logger.info("Starting training...")
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=n_epochs,
        callbacks=[checkpoint_cb, early_stop_cb],
        verbose=1
    )
    return history


# -----------------------------------------------------------------------------
# Inference
# -----------------------------------------------------------------------------
def get_spectrogram_inference(filepath, frame_length, frame_step):
    audio_binary = tf.io.read_file(filepath)
    waveform = decode_audio(audio_binary)
    waveform = tf.cast(waveform, tf.float32)
    spectrogram = tf.signal.stft(waveform, frame_length=frame_length, frame_step=frame_step)
    spectrogram = tf.abs(spectrogram)
    return tf.expand_dims(spectrogram, axis=-1)


def predict_audio(model, test_path, vocabulary, frame_length, frame_step):
    spectrogram = get_spectrogram_inference(test_path, frame_length, frame_step)
    predictions = model.predict(tf.expand_dims(spectrogram, axis=0))
    input_len = np.ones(predictions.shape[0]) * predictions.shape[1]
    decoded, _ = tf.keras.backend.ctc_decode(predictions, input_length=input_len, greedy=True)
    decoded_indices = decoded[0].numpy()[0]
    out_str = "".join([vocabulary[i] for i in decoded_indices if i < len(vocabulary)])
    return out_str


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main(config_path: str):
    # Load config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Set seeds
    set_seed(42)

    # Config params
    dataset_dir = config["data"]["dataset_dir"]
    checkpoint_path = config["data"]["checkpoint_path"]
    batch_size = config["training"]["batch_size"]
    learning_rate = config["training"]["learning_rate"]
    n_epochs = config["training"]["n_epochs"]
    patience = config["training"]["patience"]
    frame_length = config["model"]["frame_length"]
    frame_step = config["model"]["frame_step"]

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    # Dataset
    metadata_path, wav_dir = extract_dataset(dataset_dir)
    filepaths, transcriptions = load_transcriptions(metadata_path, wav_dir)
    vocabulary = create_vocabulary()
    train_dataset, val_dataset = prepare_dataset(filepaths, transcriptions, vocabulary,
                                                 batch_size, frame_length, frame_step)

    # Model
    input_shape = (None, 129, 1)
    model = build_model(input_shape, len(vocabulary))
    model.summary(print_fn=logger.info)

    if os.path.exists(checkpoint_path):
        logger.info("Loading best saved model...")
        model = load_model(checkpoint_path, custom_objects={'ctc_loss': ctc_loss})
    else:
        logger.info("Training new model...")
        train_model(model, train_dataset, val_dataset, checkpoint_path,
                    learning_rate, n_epochs, patience)

    # Test inference
    test_file = os.path.join(wav_dir, "LJ001-0005.wav")
    prediction = predict_audio(model, test_file, vocabulary, frame_length, frame_step)
    logger.info(f"Prediction on sample: {prediction}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ASR Training Script")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Path to configuration YAML file")
    args = parser.parse_args()
    main(args.config)
