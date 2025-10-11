#include <iostream>
#include <vector>
#include <cmath>
#include "layer2_Conv2D_biases.h"
#include "layer2_Conv2D_weights.h"
#include "layer4_Conv2D_biases.h"
#include "layer4_Conv2D_weights.h"
#include "layer8_Dense_biases.h"
#include "layer8_Dense_weights.h"
#include "layer9_Dense_biases.h"
#include "layer9_Dense_weights.h"
#include "image_28x28_2.h"

using namespace std;



void AFFICHER_MATRICE(int line_size, int col_size, float tableau[]) {
    for (int i = 0; i < line_size; i++) {
        for (int j = 0; j < col_size; j++) {
            cout << tableau[j + i * col_size] << " ";
        }
        cout << endl;
    }
}

template<int length>
void NORMALISATIONSIMPLE(float input_image[length*length], float normalized_image[length*length]){
	for (int i = 0; i<length*length; i++){
		normalized_image[i] = 1 - (input_image[i] / 255.0);
	}
}

template<int length>
void GREYSCALE(float image_color[length*length*3], float image_grey[length*length]){
	for (int i = 0; i<length*length; i++){
		image_grey[i] = 0.299*image_color[i] + 0.587*image_color[i+length*length] + 0.114*image_color[i+2*length*length];
	}
}

// En entrée : image d'entrée du réseau et tableau avec largeur et longueur +2 rempli de 0.
template <int length>
void PADDING(float input_image[length*length], float image_padded[(length+2)*(length+2)]){ //OK
  for (int i = 0; i<length; i++){ //lignes
      for (int j = 0; j<length; j++){ //colonnes
				image_padded[(i+1)*(length+2) + (j+1)] = input_image[i*length + j];
    }
  }
}

//template <int length, int nb_filt_1>
//void CONVOLUTION2D(float image_padded[(length+2)*(length+2)], float weights[3*3*nb_filt_1], float convolution_output[length*length*nb_filt_1], float biases[nb_filt_1]){
//	for (int k = 0; k<nb_filt_1; k++){
//		for (int i = 0; i<length; i++){
//			for (int j = 0; j<length; j++){
//				float sum = 0.0f;
//				for (int l = 0; l<3; l++){
//					for (int c = 0; c<3; c++){
//						sum = sum + (image_padded[(i+l)*(length+2)+(j+c)] * weights[k*3*3 + 3*l + c]);
//					}
//				}
//				convolution_output[k*length*length + length*i + j] = sum + biases[k];
//			}
//		}
//	}
//}

// length : largeur/hauteur de l'image d'entrée
// in_channels : nombre de canaux en entrée (ex : 1 pour gris, 3 pour RGB)
// out_channels : nombre de filtres / canaux en sortie
template<int length, int in_channels, int out_channels>
void CONVOLUTION2D_MULTI(float image_padded[(length+2)*(length+2)*in_channels],
                         float weights[3*3*in_channels*out_channels],
                         float convolution_output[length*length*out_channels],
                         float biases[out_channels])
{
    for (int k = 0; k < out_channels; k++) {         // pour chaque filtre / canal de sortie
        for (int i = 0; i < length; i++) {          // ligne
            for (int j = 0; j < length; j++) {      // colonne
                float sum = 0.0f;
                for (int c = 0; c < in_channels; c++) {  // canal d'entrée
                    for (int l = 0; l < 3; l++) {       // filtre ligne
                        for (int m = 0; m < 3; m++) {   // filtre colonne
                            //int img_idx = c*(length+2)*(length+2) + (i+l)*(length+2) + (j+m);.
                            //int w_idx = k*3*3*in_channels + c*3*3 + l*3 + m;
                            //sum += image_padded[img_idx] * weights[w_idx];
                            sum += image_padded[c*(length+2)*(length+2) + (i + l)*(length+2) + (j + m)] * weights[((l*3 + m)*in_channels + c)*out_channels + k];
                        }
                    }
                }
                convolution_output[k*length*length + i*length + j] = sum + biases[k];
            }
        }
    }
}


template<int length>
void RELU(float input_image[length], float relu_image[length]){
	for (int i = 0; i<length; i++){
		if (input_image[i] > 0.0f){
			relu_image[i] = input_image[i];
		}
		else{
			relu_image[i] = 0.0f;
		}
	}
}

float MAX(float a1, float a2, float a3, float a4){
	float sum = a1;
	if (a2 > sum){
		sum = a2;
	} 
	if (a3 > sum){
		sum = a3;
	}
	if (a4 > sum){
		sum = a4;
	}
	return sum;
}

template<int length>
void MAXPOOL(float input_image[length*length], float output_image[(length/2)*(length/2)]){ //length doit être paire
	for (int i = 0; i<length/2; i++){
		for (int j = 0; j<length/2; j++){
			output_image[i*(length/2) + j] = MAX(input_image[2*i*length + 2*j], input_image[2*i*length + 2*j+1], input_image[(2*i+1)*length + 2*j], input_image[(2*i+1)*length + 2*j+1]); 
		}
	}
}

template<int input_size, int nb_neurons>
void FULLYCONNECTED(float input_vector[input_size], float output_vector[nb_neurons], float weights[nb_neurons*input_size], float biases[nb_neurons]){
	for (int i = 0; i<nb_neurons; i++){
		float sum = 0.0f;
		for (int j = 0; j<input_size; j++){
			sum = sum + input_vector[j]*weights[j*nb_neurons + i];
		}
		output_vector[i] = sum + biases[i];
	}
}

//#include <cmath> // pour expf

template<int nb_caract>
void SOFTMAX(const float input_vector[nb_caract], float output_vector[nb_caract]) {
    float max_val = input_vector[0];
    for (int i = 1; i < nb_caract; i++)
        if (input_vector[i] > max_val) max_val = input_vector[i];
    float sum = 0.0f;
    for (int i = 0; i < nb_caract; i++) {
        output_vector[i] = expf(input_vector[i] - max_val);
        sum += output_vector[i];
    }
    for (int i = 0; i < nb_caract; i++) {
        output_vector[i] /= sum;
    }
}

template<int length>
int MAXINDICE(const float input_vector[length]) {
    float max_val = input_vector[0];
    int indice = 0;
    for (int i = 1; i < length; i++) {
        if (input_vector[i] > max_val) {
            max_val = input_vector[i];
            indice = i;
        }
    }
    return indice;
}


//int main(){
//	// -------- 1. Image d'entrée --------
//    const int IMG_SIZE = 28;
//    float image[IMG_SIZE*IMG_SIZE]; // à remplir avec ton image MNIST
//    float image_padded[(IMG_SIZE+2)*(IMG_SIZE+2)];
//    
//	GREYSCALE<IMG_SIZE>(image_rgb, image);
//
//    // Normalisation
//    float image_norm[IMG_SIZE*IMG_SIZE];
//
//	NORMALISATIONSIMPLE<IMG_SIZE>(image, image_norm);
//
//    // -------- 2. 1ère couche Conv2D + ReLU + MaxPool --------
//    const int F1 = 32;
//    float conv1[IMG_SIZE*IMG_SIZE*F1];
//    float relu1[IMG_SIZE*IMG_SIZE*F1];
//    float pool1[(IMG_SIZE/2)*(IMG_SIZE/2)*F1];
//
//    // Padding et convolution
//    for(int f=0; f<F1; f++){
//        PADDING<IMG_SIZE>(image_norm, image_padded);
//        CONVOLUTION2D<IMG_SIZE, F1>(image_padded, layer2_Conv2D_weights, conv1, layer2_Conv2D_biases);
//    }
//
//    // ReLU
//    RELU<IMG_SIZE*IMG_SIZE*F1>(conv1, relu1);
//
//    // MaxPool 2x2
//    MAXPOOL<IMG_SIZE>(relu1, pool1);
//
//    // -------- 3. 2ème couche Conv2D + ReLU + MaxPool --------
//    const int F2 = 64;
//    const int SIZE2 = IMG_SIZE/2; // 14
//    float conv2[SIZE2*SIZE2*F2];
//    float relu2[SIZE2*SIZE2*F2];
//    float pool2[(SIZE2/2)*(SIZE2/2)*F2]; // 7x7x64
//
//    for(int f=0; f<F2; f++){
//        PADDING<SIZE2>(pool1, image_padded);
//        CONVOLUTION2D<SIZE2, F2>(image_padded, layer4_Conv2D_weights, conv2, layer4_Conv2D_biases);
//    }
//
//    RELU<SIZE2*SIZE2*F2>(conv2, relu2);
//    MAXPOOL<SIZE2>(relu2, pool2);
//
//    // -------- 4. Flatten --------
//    const int FLATTEN_SIZE = (SIZE2/2)*(SIZE2/2)*F2; // 7*7*64 = 3136
//    float flatten[FLATTEN_SIZE];
//    for(int i=0; i<FLATTEN_SIZE; i++) flatten[i] = pool2[i];
//
//    // -------- 5. Dense(128) + ReLU --------
//    const int DENSE1 = 128;
//    float dense1_out[DENSE1];
//    FULLYCONNECTED<FLATTEN_SIZE, DENSE1>(flatten, dense1_out, layer8_Dense_weights, layer8_Dense_biases);
//
//    // ReLU
//    for(int i=0; i<DENSE1; i++)
//        dense1_out[i] = dense1_out[i] > 0 ? dense1_out[i] : 0;
//
//    // -------- 6. Dense(10) + Softmax --------
//    const int DENSE2 = 10;
//    float dense2_out[DENSE2];
//    FULLYCONNECTED<DENSE1, DENSE2>(dense1_out, dense2_out, layer9_Dense_weights, layer9_Dense_biases);
//
//    float output[DENSE2];
//    SOFTMAX<DENSE2>(dense2_out, output);
//
//    // -------- 7. Résultat --------
//    int prediction = MAXINDICE<DENSE2>(output);
//    cout << "Prédiction du chiffre : " << prediction << endl;
//
//    return 0;
//
//  return 0;
//};


int main() {
    const int IMG_SIZE = 28;
    const int F1 = 32;
    const int F2 = 64;

    // --- 1. Image d'entrée ---
    float image_norm[IMG_SIZE*IMG_SIZE];
    float* image_padded1 = new float[(IMG_SIZE+2)*(IMG_SIZE+2)]();

    //GREYSCALE<IMG_SIZE>(image_rgb, image_gray);         // RGB -> gris
    NORMALISATIONSIMPLE<IMG_SIZE>(image_grey, image_norm);

    // --- 2. 1ère couche Conv2D + ReLU + MaxPool ---
    float* conv1 = new float[IMG_SIZE*IMG_SIZE*F1];
    float* relu1 = new float[IMG_SIZE*IMG_SIZE*F1];
    float* pool1 = new float[(IMG_SIZE/2)*(IMG_SIZE/2)*F1];

    PADDING<IMG_SIZE>(image_norm, image_padded1);
    CONVOLUTION2D_MULTI<IMG_SIZE, 1, F1>(image_padded1, layer2_Conv2D_weights, conv1, layer2_Conv2D_biases);

    RELU<IMG_SIZE*IMG_SIZE*F1>(conv1, relu1);
    
    // MaxPool 2x2 sur chaque canal
    for(int f = 0; f < F1; f++) {
        MAXPOOL<IMG_SIZE>(&relu1[f*IMG_SIZE*IMG_SIZE], &pool1[f*(IMG_SIZE/2)*(IMG_SIZE/2)]);
    }

    // --- 3. 2ème couche Conv2D + ReLU + MaxPool ---
    const int SIZE2 = IMG_SIZE/2; // 14
    float* image_padded2 = new float[(SIZE2+2)*(SIZE2+2)*F1]();
    float* conv2 = new float[SIZE2*SIZE2*F2];
    float* relu2 = new float[SIZE2*SIZE2*F2];
    float* pool2 = new float[(SIZE2/2)*(SIZE2/2)*F2]; // 7x7x64

    // Padding multi-canaux
    for(int c = 0; c < F1; c++) {
        PADDING<SIZE2>(&pool1[c*SIZE2*SIZE2], &image_padded2[c*(SIZE2+2)*(SIZE2+2)]);
    }

    CONVOLUTION2D_MULTI<SIZE2, F1, F2>(image_padded2, layer4_Conv2D_weights, conv2, layer4_Conv2D_biases);
    RELU<SIZE2*SIZE2*F2>(conv2, relu2);

    // MaxPool 2x2 sur chaque canal
    for(int f = 0; f < F2; f++) {
        MAXPOOL<SIZE2>(&relu2[f*SIZE2*SIZE2], &pool2[f*(SIZE2/2)*(SIZE2/2)]);
    }

    // --- 4. Flatten ---
    const int FLATTEN_SIZE = (SIZE2/2)*(SIZE2/2)*F2; // 7*7*64 = 3136
    float* flatten = new float[FLATTEN_SIZE];
    for(int i = 0; i < FLATTEN_SIZE; i++) flatten[i] = pool2[i];

    // --- 5. Dense(128) + ReLU ---
    const int DENSE1 = 128;
    float* dense1_out = new float[DENSE1];
    FULLYCONNECTED<FLATTEN_SIZE, DENSE1>(flatten, dense1_out, layer8_Dense_weights, layer8_Dense_biases);

    for(int i = 0; i < DENSE1; i++)
        dense1_out[i] = dense1_out[i] > 0 ? dense1_out[i] : 0;

    // --- 6. Dense(10) + Softmax ---
    const int DENSE2 = 10;
    float* dense2_out = new float[DENSE2];
    FULLYCONNECTED<DENSE1, DENSE2>(dense1_out, dense2_out, layer9_Dense_weights, layer9_Dense_biases);

    float* output = new float[DENSE2];
    SOFTMAX<DENSE2>(dense2_out, output);

    for (int ind = 0; ind<10; ind++){
        cout << output[ind] << " ";
    }

    // --- 7. Résultat ---
    int prediction = MAXINDICE<DENSE2>(output);
    cout << endl << "Prédiction du chiffre : " << prediction << endl;

    // --- 8. Nettoyage mémoire ---
    delete[] image_padded1;
    delete[] image_padded2;
    delete[] conv1; delete[] relu1; delete[] pool1;
    delete[] conv2; delete[] relu2; delete[] pool2;
    delete[] flatten; delete[] dense1_out; delete[] dense2_out; delete[] output;

    return 0;
}