#include <ATen/core/TensorBody.h>
#include <torch/nn/modules/transformer.h>
#include <torch/torch.h>
#include <iostream>
#include <string>
#include <vector>


class Tokenizer {
public:
    std::vector<std::string> vocabulary;
    Tokenizer(std::string dataPath) {
        // load the vocabulary from vocab.txt,
    }


};


class TransformerBlock {
public:

};


class Network {
public:
    torch::Tensor token_embeddings;
    torch::Tensor positional_embeddings;
    torch::Tensor unembedding_matrix;
    std::vector<TransformerBlock> transformerBlocks;


    void initModelWeights() {

    }

    void loadExistingModel() {

    }

    torch::Tensor forwardPass() {

    }

};



void inference(std::string prompt, torch::Device device) {
    /*
     * Call the tokenizer function to return the list of
     */
}

void train(std::string dataPath, torch::Device device) {

}

int main(int argc, char** argv) {
  torch::Device device = torch::mps::is_available() ? torch::kMPS : torch::kCPU;

  // argv[0] is the program itself, argv[1] the mode, argv[2] the prompt or data file.
  std::string mode = argc == 3 ? argv[1] : "";

  if (mode == "train") {
    train(argv[2], device);
  } else if (mode == "generate") {
    inference(argv[2], device);
  } else {
    std::cerr << "Usage:\n"
              << "  " << argv[0] << " train <data file>\n"
              << "  " << argv[0] << " generate \"<prompt>\"\n";
    return 1;
  }
}
