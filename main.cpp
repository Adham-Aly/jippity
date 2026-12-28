#include <ATen/core/TensorBody.h>
#include <ATen/core/grad_mode.h>
#include <ATen/ops/layer_norm.h>
#include <ATen/ops/relu.h>
#include <ATen/ops/softmax.h>
#include <cmath>
#include <torch/csrc/autograd/generated/variable_factories.h>
#include <torch/nn/modules/transformer.h>
#include <torch/torch.h>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>


class Tokenizer {
public:
    std::vector<std::string> vocabulary;                 // ID -> token
    std::unordered_map<std::string, int64_t> tokenToId;  // token -> ID

    Tokenizer(std::string dataPath) {
        // One token per line. A token's ID is its index in the vector.
        std::ifstream file(dataPath);
        TORCH_CHECK(file.is_open(), "could not open vocabulary file: ", dataPath);

        std::string line;
        while (std::getline(file, line)) {
            if (!line.empty()) vocabulary.push_back(line);
        }
        // Added here because editors strip a lone space, and a line break separates tokens.
        vocabulary.push_back(" ");
        vocabulary.push_back("\n");

        for (size_t id = 0; id < vocabulary.size(); id++) {
            tokenToId[vocabulary[id]] = id;
        }
    }

    // Text -> IDs. Each character is one token.
    std::vector<int64_t> encode(const std::string& text) const {
        std::vector<int64_t> ids;
        for (size_t i = 0; i < text.size(); i++) {
            auto match = tokenToId.find(std::string(1, text[i]));
            TORCH_CHECK(match != tokenToId.end(),
                        "character '", text[i], "' at position ", i, " is not in the vocabulary");
            ids.push_back(match->second);
        }
        return ids;
    }

    // IDs -> text.
    std::string decode(const std::vector<int64_t>& ids) const {
        std::string text;
        for (int64_t id : ids) {
            text += vocabulary.at(id);
        }
        return text;
    }
};


// A matrix of small random numbers, marked as a weight so autograd computes its gradient.
// This is our randomMatrix helper function, which takes in as a parameter
// a pytorch "device" - so it creates the tensor for us on the GPU.
// Furthermore, it also marks it as "requires_grad_" which makes the
// autograd engine include it for our backprop later on.
torch::Tensor randomMatrix(int64_t rows, int64_t cols, torch::Device device) {
    torch::Tensor matrix = torch::randn({rows, cols}, device) * 0.02;
    matrix.requires_grad_(true);
    return matrix;
}

// Starting LayerNorm scale: all ones, so it has no effect until it's trained.
torch::Tensor initialScale(int64_t size, torch::Device device) {
    torch::Tensor scale = torch::ones({size}, device);
    scale.requires_grad_(true);
    return scale;
}

// Starting LayerNorm shift: all zeros, so it has no effect until it's trained.
torch::Tensor initialShift(int64_t size, torch::Device device) {
    torch::Tensor shift = torch::zeros({size}, device);
    shift.requires_grad_(true);
    return shift;
}


class TransformerBlock {
public:
    // These are passed in by the Network itself.
    int d_model, num_heads, d_head;

    // the "W" matrices for all the heads in the attention block.
    // Remember these are "wide" matrices - each of the individual heads' W matrices
    // are placed side by side to form these three matrices here.
    // Token vectors are stored as rows, so we multiply like this: Q = X * Wq.
    torch::Tensor Wq, Wk, Wv;
    torch::Tensor Wo; // this is stored as a "tall" matrix, consisting of each head's own Wo matrix.
    torch::Tensor Win_mlp, Wout_mlp;

    // learned LayerNorm Parameters for the Attention Block, and MLP block
    torch::Tensor attnScale, attnShift;
    torch::Tensor mlpScale, mlpShift;


    TransformerBlock(int d_model, int num_heads, int d_head) {
        this->d_model = d_model;
        this->num_heads = num_heads;
        this->d_head = d_head;
    }
};

/* we will hardcode our model's architecture.
 * We will have embedding space dimension 128.
 * We will have 4 self-attention heads per attention block.
 * So each attention head will have dimension 128/4 = 32.
 * We will have 4 transformer blocks.
*/
class Network {
public:

    int d_model, num_heads, d_head, num_blocks;
    int vocab_size, max_tokens; // max_tokens is the longest input the model can take.

    torch::Tensor token_embeddings;
    torch::Tensor positional_embeddings;
    torch::Tensor unembedding_matrix;
    std::vector<TransformerBlock> transformerBlocks;

    torch::Tensor lastLN_scale, lastLN_shift; // the last LayerNorm's learned parameters.

    Network(int d_model, int num_heads, int d_head, int num_blocks,
            int vocab_size, int max_tokens, torch::Device device) {
        this->d_model = d_model;
        this->num_heads = num_heads;
        this->d_head = d_head;
        this->num_blocks = num_blocks;
        this->vocab_size = vocab_size;
        this->max_tokens = max_tokens;

        // One row per token in the vocabulary, and one row per position.
        token_embeddings = randomMatrix(vocab_size, d_model, device);
        positional_embeddings = randomMatrix(max_tokens, d_model, device);

        // Token vectors are rows, so every matrix below is (input size, output size), used as X * W.
        unembedding_matrix = randomMatrix(d_model, vocab_size, device);
        lastLN_scale = initialScale(d_model, device);
        lastLN_shift = initialShift(d_model, device);

        const int64_t all_heads = static_cast<int64_t>(num_heads) * d_head;  // width of all the heads side by side
        const int64_t d_mlp = static_cast<int64_t>(4) * d_model;             // hidden size of the MLP

        // creating our transformer blocks and their assosicated parameters.
        for (int i = 0; i < num_blocks; i++) {
            TransformerBlock block(d_model, num_heads, d_head);
            block.Wq = randomMatrix(d_model, all_heads, device);
            block.Wk = randomMatrix(d_model, all_heads, device);
            block.Wv = randomMatrix(d_model, all_heads, device);
            block.Wo = randomMatrix(all_heads, d_model, device);

            block.Win_mlp = randomMatrix(d_model, d_mlp, device);
            block.Wout_mlp = randomMatrix(d_mlp, d_model, device);

            block.attnScale = initialScale(d_model, device);
            block.attnShift = initialShift(d_model, device);
            block.mlpScale = initialScale(d_model, device);
            block.mlpShift = initialShift(d_model, device);

            transformerBlocks.push_back(block);
        }
    }



    void loadExistingModel(const std::string pathToModel) {
        /*
         * This function overwrites the "default" configuration and loads in whatever model is here.
        */
    }

    void saveModel(std::string savePath) {

    }

    torch::Tensor forwardPass(torch::Tensor ids) {
        // first step: generate the embedding matrix X
        // Extract the raw embedding vectors from the embedding matrix
        int64_t T = ids.size(0);

        torch::Tensor E = token_embeddings.index({ids});  // (T, d_model)
        torch::Tensor X = E + positional_embeddings.slice(0, 0, T);  // (T, d_model)

        for (auto& block : transformerBlocks) {
            torch::Tensor X_normalized = torch::layer_norm(X, {d_model}, block.attnScale, block.attnShift);

            // Now compute the Q, K, V 3D tensors from the X*W "wide" matrix multiplications
            // Initially, we are going to compute Q, K, V, as normal, "WIDE" 2D matrices
            // from a series of matrix multiplications between the wide W^Q, W^K, W^V, and X.
            // Then we are going to "split" each of them (so basically just reshape them) so that
            // they are 3D, instead of 2D. So instead of being stacked on top of each other, the individual heads'
            // Q^(i), K^(i), and V^(i) - which are what the resultant "wide" Q, K, V matrices are currently made up
            // of after the computations we just did - will be reshaped to be "in front of each other" in 3D. We
            // then reassign Q, K, and V, to be those reshaped 3D tensors, where each "layer"/"page" is going to be
            // a specific head's Q, K, V matrix.

            torch::Tensor Q = torch::matmul(X_normalized, block.Wq);
            torch::Tensor K = torch::matmul(X_normalized, block.Wk);
            torch::Tensor V = torch::matmul(X_normalized, block.Wv);

            // now, we "split the heads".
            // this transposing IS NOT part of the actual math on paper - this is
            // to accomodate a quirk with how torch's tensors are actually stored
            // and how the reshape function operates on them.
            Q = Q.reshape({T, num_heads, d_head}).transpose(0, 1);
            K = K.reshape({T, num_heads, d_head}).transpose(0, 1);
            V = V.reshape({T, num_heads, d_head}).transpose(0, 1);


            // now, create the raw scores matrices for each head, stored in a 3D tensor, S
            // since it is each individual head's Key matrix is transposed,
            // that means when doing this tensor multiplication, we have
            // to transpose only the last two dimensions of the 3D tensor K.
            torch::Tensor S = torch::matmul(Q, K.transpose(-2, -1));

            // do the other operations on S to turn it into the attention tensor.
            S = S / std::sqrt(d_head);

            // for applying the causal mask, we will use the .tril() function that
            // automatically keeps the lower left triangle of a given matrix for us,
            // and sets everything above the diagonal to zero.
            torch::Tensor causal_mask = torch::ones({T, T}, S.device()).tril();
            S = S.masked_fill(causal_mask == 0, -INFINITY);

            // Now we will apply softmax, row by row. On paper (or in the intuitive grid view),
            // this is like taking one token's query (a row of S) and softmaxxing its scores
            // across all the keys (the columns of S), so that each row adds up to 1.
            torch::Tensor A = torch::softmax(S, -1);

            // Now we will compute the Z matrix, which contains the updates to be
            // made to each token's embedding vector, before first applying the value "up" matrix (the output matrix).
            torch::Tensor Z = torch::matmul(A, V);

            // now we go back down from 3D, to 2D, arranging each head's Z matrix
            // shoulder to shoulder in one 2D matrix, instead of "in front of each
            // other" as they werel, in the 3D tensor.
            // We once again do a transpose for the same reason as before - not part of
            // the math, but just the way the reshape function in torch works.
            Z = Z.transpose(0, 1).reshape({T, num_heads * d_head});
            // Then, we compute ∆X
            torch::Tensor deltaX = torch::matmul(Z, block.Wo);

            // Finally, we update the original pre-normalized X
            torch::Tensor X_mlp = X + deltaX;

            // Now we will move onto the MLP block
            torch::Tensor X_mlp_normalized = torch::layer_norm(X_mlp, {d_model}, block.mlpScale, block.mlpShift);
            // So each row in X_mlp_normalized is an "input vector" that make up the neurons of the input layer.
            // Now calculate U, where each row is a vector consisting of the "preactivations" of the first (and only)
            // hidden layer, and then H, the activations of the hidden layer, for each vector that's inputted into the MLP.
            torch::Tensor U = torch::matmul(X_mlp_normalized, block.Win_mlp); // Win_mlp is the weights of the hidden layer.
            torch::Tensor H = torch::relu(U);
            // finally, compute the output of the MLP block for each vector
            torch::Tensor mlp_Output = torch::matmul(H, block.Wout_mlp);

            // now finally adding the MLP's output to all the inputted vectors coming into it, and then updating X to be the final output.
            // This output will be the input of each transformer block.
            torch::Tensor X_final = X_mlp + mlp_Output;
            X = X_final;
        }

        // Now we will write the code for what happens after the last transformer block has finished running
        torch::Tensor F = torch::layer_norm(X, {d_model}, lastLN_scale, lastLN_shift);
        // now create the logits matrix
        torch::Tensor L = torch::matmul(F, unembedding_matrix); // remember the unembedding matrix maps each vector up to the full vocab_size subspace
        // finally, create the final probabilities matrix.
        torch::Tensor P = torch::softmax(L, -1);
        return P;
    }

};



void inference(std::string prompt, torch::Device device) {
    torch::NoGradGuard no_grad;

    Tokenizer tokenizer("vocabulary.txt");
    Network network(128, 4, 32, 4, tokenizer.vocabulary.size(), 256, device);

    auto ids = torch::tensor(tokenizer.encode(prompt));
    auto scores = network.forwardPass(ids);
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
