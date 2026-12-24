#include <torch/torch.h>
#include <iostream>

int main() {
  torch::Device device = torch::mps::is_available() ? torch::kMPS : torch::kCPU;
  std::cout << device << "\n" << torch::rand({2, 3}, device) << "\n";
}
