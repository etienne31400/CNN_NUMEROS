import tensorflow as tf
import numpy as np
import os

# Charger ton modèle entraîné
model = tf.keras.models.load_model("mon_cnn_mnist.h5")

# Dossier de sortie
output_dir = "poids_npy"
os.makedirs(output_dir, exist_ok=True)

print(f"Export des poids vers {output_dir}/")

# Parcourir les couches du modèle
for i, layer in enumerate(model.layers):
    weights = layer.get_weights()
    if len(weights) == 0:
        continue  # couche sans poids (Flatten, Dropout, etc.)

    # Nom lisible
    layer_name = f"layer{i}_{layer.__class__.__name__}"
    print(f"  ➜ {layer_name}")

    # Sauvegarde en .npy
    if len(weights) == 2:
        W, b = weights
        np.save(os.path.join(output_dir, f"{layer_name}_weights.npy"), W)
        np.save(os.path.join(output_dir, f"{layer_name}_biases.npy"), b)
    elif len(weights) == 1:
        np.save(os.path.join(output_dir, f"{layer_name}_weights.npy"), weights[0])

print("\n✅ Export terminé !")

