import numpy as np
from tensorflow.keras.models import load_model
import os

# --- 1. Charger le modèle entraîné ---
model_path = "mon_cnn_mnist.h5"   # ton modèle sauvegardé après entraînement
model = load_model(model_path)
print(f"Modèle chargé depuis : {model_path}")

# --- 2. Créer un dossier pour sauvegarder les poids ---
save_dir = "model_weights"
os.makedirs(save_dir, exist_ok=True)

# --- 3. Parcourir les couches et extraire les poids/biais ---
for i, layer in enumerate(model.layers):
    weights = layer.get_weights()  # renvoie [weights, biases] ou [] si la couche n’a pas de paramètres
    
    if len(weights) == 0:
        # Couches comme MaxPooling ou Flatten n'ont pas de poids
        continue
    
    w, b = weights
    # Sauvegarder dans des fichiers .npy
    np.save(os.path.join(save_dir, f"layer_{i}_{layer.name}_weights.npy"), w)
    np.save(os.path.join(save_dir, f"layer_{i}_{layer.name}_biases.npy"), b)
    
    print(f"✅ Couche {i}: {layer.name}")
    print(f"   Weights shape: {w.shape}")
    print(f"   Biases shape: {b.shape}")
    print("---")

print(f"\nTous les poids ont été sauvegardés dans le dossier '{save_dir}/'")
