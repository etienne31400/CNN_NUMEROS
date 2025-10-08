#include <iostream>
#include <vector>
using namespace std;



void AFFICHER_MATRICE(int line_size, int col_size, float tableau[]) {
    for (int i = 0; i < line_size; i++) {
        for (int j = 0; j < col_size; j++) {
            cout << tableau[j + i * col_size] << " ";
        }
        cout << endl;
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

template <int length, int nb_filt_1>
void CONVOLUTION2D(float image_padded[(length+2)*(length+2)], float weights[3*3*nb_filt_1], float convolution_output[length*length*nb_filt_1]){
	for (int k = 0; k<nb_filt_1; k++){
		for (int i = 0; i<length; i++){
			for (int j = 0; j<length; j++){
				float sum = 0.0f;
				for (int l = 0; l<3; l++){
					for (int c = 0; c<3; c++){
						sum = sum + (image_padded[(i+l)*(length+2)+(j+c)] * weights[k+nb_filt_1*3*l+nb_filt_1*c]);
					}
				}
				convolution_output[k+length*nb_filt_1*i+nb_filt_1*j] = sum;
			}
		}
	}
}

template<int length>
void RELU(float input_image[length*length], float relu_image[length*length]){
	for (int i = 0; i<length*length; i++){
		if (input_image[i] > 0.0f){
			relu_image[i] = input_image[i];
		}
		else{
			relu_image[i] = 0.0f;
		}
	}
}

int main(){
	float mat[25];
	for (int i = 0; i < 25; i++)
    mat[i] = i+1;

	float mat_convo[25];

	float weights[] = {5, 9, 2, 4, 1, 6, 7, 3, 5};

	float mat_padding[49];
	for (int j = 0; j < 49; j++)
    mat_padding[j] = 0.0f;

	PADDING<5>(mat, mat_padding);

	//CONVOLUTION2D<5,1>(mat_padding, weights, mat_convo);

  AFFICHER_MATRICE(7, 7, mat_padding);

  return 0;
};