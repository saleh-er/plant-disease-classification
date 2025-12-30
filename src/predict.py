import tensorflow as tf
import numpy as np
import cv2

def predict_disease(image_path, model_path):
    model = tf.keras.models.load_model(model_path)
    
    # Charger et préparer l'image
    img = cv2.imread(image_path)
    img = cv2.resize(img, (128, 128))
    img = np.expand_dims(img, axis=0) / 255.0
    
    # Prédiction
    prediction = model.predict(img)
    class_idx = np.argmax(prediction)
    
    # Note : Il faudra mapper class_idx avec les noms de tes dossiers
    print(f"Classe détectée : {class_idx}")

if __name__ == "__main__":
    predict_disease('test.jpg', 'models/plant_disease_model.h5')