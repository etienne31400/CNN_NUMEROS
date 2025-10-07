#include <iostream>
#include <vector>
using namespace std;

vector<float> 

template <int length, int nb_filt_1>


// En entrée : image d'entrée du réseau et tableau avec largeur et longueur +2 rempli de 0.
void PADDING(float input_image[length*length], float image_padded[(length+2)*(length+2)]){
  for (int i = 0; i<length; i++){ //lignes
      for (int j = 0; j<length; j++){ //colonnes
				image_padded[(i+1) + length*(j+1)] = input_image[i + length*j];
    }
  }

}

void CONVOLUTION2D(float image_padded[(length+2)*(length+2)], float convolution_output[length*length*nb_filt_1]){
	for (int k; k<nb_filt_1; k++){
		int sum = 0;
		for (int i; i<length; i++){
			for (int j; j<length; j++){
				for (int l; l<3; l++){
					for (int c; c<3; c++){
						sum = sum + (image_padded[(i+l)*length+(j+c)] * weitghts[k+nb_filt_1*3*l+nb_filt1*c]);
					}
				}
				convolution_output[k+nb_filt_1*nb_filt1*c*i+nb_filt_1*j] = sum;
			}
		}
	}
}



void main(){

};