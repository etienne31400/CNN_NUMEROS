import numpy as np
from tensorflow.keras.preprocessing import image
import os

def image_to_header_raw_float(img_path, output_path="image_28x28.h", var_name="image_grey"):
    # 1. Charger l'image en niveaux de gris et 28x28
    img = image.load_img(img_path, color_mode="grayscale", target_size=(28, 28))
    img_array = image.img_to_array(img).astype(np.float32)  # on garde des float entre 0 et 255

    # 2. Aplatir
    img_flat = img_array.flatten()

    # 3. Écrire dans un .h
    with open(output_path, "w") as f:
        f.write(f"#ifndef IMAGE_28X28_H\n#define IMAGE_28X28_H\n\n")
        f.write(f"float {var_name}[784] = {{\n")
        for i in range(784):
            val = f"{img_flat[i]:.1f}f"
            f.write(val + (", " if i < 783 else ""))
            if (i + 1) % 16 == 0:
                f.write("\n")
        f.write("};\n\n#endif\n")

    print(f"✅ Image brute exportée (en float) dans {output_path}")

# Exemple d'utilisation
image_to_header_raw_float(
    "/home/vboxuser/Documents/CNN_Numeros/image_CNN.png",
    "image_28x28_1.h"
)

image_to_header_raw_float(
    "/home/vboxuser/Documents/CNN_Numeros/image_CNN_2.png",
    "image_28x28_2.h"
)
