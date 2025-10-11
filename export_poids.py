import numpy as np
import tensorflow as tf

# Charger le modèle
model = tf.keras.models.load_model("mon_cnn_mnist.h5")

# Fonction pour exporter un tableau NumPy en fichier .h C++
def export_to_hfile(array, name, filename):
    with open(filename, "w") as f:
        f.write(f"float {name}[{array.size}] = {{\n")
        flat = array.flatten()
        for i, val in enumerate(flat):
            f.write(f"{val}f")
            if i != len(flat) - 1:
                f.write(", ")
            if (i + 1) % 10 == 0:
                f.write("\n")
        f.write("\n};\n")
    print(f"Exported {filename} (shape={array.shape})")

# Parcourir toutes les couches
for idx, layer in enumerate(model.layers):
    layer_type = layer.__class__.__name__
    if layer_type in ["Conv2D", "Dense"]:
        weights, biases = layer.get_weights()
        
        # Nom des fichiers
        w_name = f"layer{idx}_{layer_type}_weights"
        b_name = f"layer{idx}_{layer_type}_biases"
        w_file = f"{w_name}.h"
        b_file = f"{b_name}.h"
        
        # Export en .h
        export_to_hfile(weights, w_name, w_file)
        export_to_hfile(biases, b_name, b_file)
