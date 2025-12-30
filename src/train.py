import tensorflow as tf
from tensorflow.keras import layers, models
from data_preprocessing import load_data

# 1. Charger les données (indique le chemin vers tes images)
data_path = 'data/raw'
train_data, val_data = load_data(data_path)

# 2. Architecture du CNN
model = models.Sequential([
    # Première couche de convolution : détecte les bords et textures
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
    layers.MaxPooling2D((2, 2)),
    
    # Deuxième couche : détecte les formes (taches sur les feuilles)
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    # Transformation en vecteur
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5), # Évite le sur-apprentissage
    layers.Dense(train_data.num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 3. Entraînement
print("Début de l'entraînement...")
model.fit(train_data, epochs=10)

# 4. Sauvegarde
model.save('models/plant_disease_model.h5')
print("Modèle sauvegardé dans models/plant_disease_model.h5")