import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
def load_data(data_dir, img_size=(128, 128), batch_size=32):
    # Augmentation de données pour rendre l'IA plus robuste
    datagen = ImageDataGenerator(
        rescale=1./255,           # Normalisation des pixels (0-1)
        rotation_range=20,        # Rotation aléatoire
        zoom_range=0.2,            # Zoom aléatoire
        horizontal_flip=True,      # Retournement horizontal
        validation_split=0.0       # 20% pour le test
    )

    train_gen = datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training'
    )

    val_gen = datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation'
    )

    return train_gen, val_gen