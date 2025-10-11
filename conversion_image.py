from PIL import Image
import numpy as np

# ---------- Paramètres ----------
input_file = "image_CNN_2.png"      # ton PNG
output_file = "image_28x28_3_2.h"  # fichier .h généré
var_name = "image_rgb"            # nom de la variable dans le .h

# ---------- Charger et redimensionner ----------
img = Image.open(input_file)
img = img.resize((28,28))
img = img.convert("RGB")  # 3 canaux
img_array = np.array(img, dtype=np.float32)  # shape (28,28,3)

# ---------- Aplatir ----------
flat_array = img_array.flatten()  # shape = (28*28*3,)

# ---------- Générer le fichier .h ----------
with open(output_file, "w") as f:
    f.write(f"float {var_name}[{flat_array.size}] = {{\n")
    for i, val in enumerate(flat_array):
        f.write(f"{val}")
        if i != flat_array.size-1:
            f.write(", ")
        if (i+1) % 12 == 0:  # 12 valeurs par ligne
            f.write("\n")
    f.write("\n};\n")

print(f"Fichier {output_file} généré avec succès !")
