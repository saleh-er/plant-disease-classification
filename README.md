# 🍃 Plant Disease Classification (Deep Learning)

Ce projet est un système de diagnostic automatisé des maladies des plantes utilisant des **Réseaux de Neurones Convolutifs (CNN)**. Il permet d'identifier si une feuille est saine ou malade à partir d'une simple photo.

##  Fonctionnalités
- **Pipeline de données** : Prétraitement, normalisation et augmentation d'images (Data Augmentation).
- **Architecture CNN** : Modèle multicouche optimisé pour la reconnaissance de motifs (taches, textures).
- **Inférence rapide** : Script de prédiction pour un diagnostic en temps réel.

## 🛠️ Stack Technique
- **Python 3.11**
- **TensorFlow / Keras** : Création et entraînement du modèle.
- **OpenCV** : Traitement d'images et redimensionnement.
- **NumPy & Scipy** : Calculs mathématiques matriciels.

##  Structure du Projet
- `src/data_preprocessing.py` : Chargement et préparation des lots d'images.
- `src/train.py` : Architecture du réseau de neurones et entraînement.
- `src/predict.py` : Script d'utilisation du modèle sur de nouvelles images.
- `models/` : Contient le modèle entraîné au format `.keras` ou `.h5`.

##  Installation
1. Activer l'environnement virtuel : `.\venv\Scripts\activate`
2. Installer les dépendances : `pip install -r requirements.txt`
3. Lancer l'entraînement : `python src/train.py`
4. Tester une image : `python src/predict.py`

##  Concepts Appris
- **Convolutions** : Extraction automatique des caractéristiques visuelles des feuilles.
- **Overfitting Prevention** : Utilisation de couches `Dropout` pour améliorer la généralisation.
- **Transfer Learning (Optionnel)** : Possibilité d'étendre le projet avec MobileNet ou ResNet.