import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

# Charger ton image (remplace le chemin)
img_path = "/home/vboxuser/Documents/CNN_Numeros/image_CNN_2.png"

# 1. Charger et redimensionner
img = tf.keras.utils.load_img(img_path, color_mode="grayscale", target_size=(28, 28))

# 2. Convertir en tableau numpy
img_array = tf.keras.utils.img_to_array(img)

# 3. Normaliser (0–1)
img_array = img_array / 255.0

# 4. (Optionnel) Inverser si ton fond est blanc et ton chiffre noir
img_array = 1 - img_array

# 5. Ajouter une dimension pour le batch
img_array = np.expand_dims(img_array, axis=0)  # shape devient (1, 28, 28, 1)

# 6. Afficher pour vérifier
plt.imshow(img_array[0].squeeze(), cmap='gray')
plt.title("Image d'entrée")
plt.show()

model = load_model("mon_cnn_mnist.h5")

# 7. Prédiction
pred = model.predict(img_array)
chiffre = np.argmax(pred)

print(f"Le modèle pense que c’est un {chiffre}")
