#pragma once
// =============================================================================
// network.h  —  Model D: Wide + Batch Norm
//
// Architecture:  784 → 1024 → 512 → 10
//
// Components:
//   Activation:       ReLU (hidden layers), Softmax (output)
//   Optimizer:        Adam (lr=0.0005, β₁=0.9, β₂=0.999, ε=1e-8)
//   Normalization:    Batch Normalization on both hidden layers
//   Regularization:   Dropout with rate 0.2
//   Weight Init:      He (Kaiming) Normal
//   Loss:             Categorical Cross-Entropy
//
// Training:
//   Batch Size: 32
//   Epochs:     20
//   Target:     ~98.4% accuracy
// =============================================================================

#include <vector>
#include <random>
#include <string>
#include "matrix.h"

// ── Hyper-parameter bundle ────────────────────────────────────────────────────
struct HyperParams {
    // Adam optimizer
    double lr         = 0.0005;     // Adam learning rate
    double beta1      = 0.9;        // Adam first moment decay
    double beta2      = 0.999;      // Adam second moment decay
    double eps        = 1e-8;       // Adam numerical stability

    // Dropout
    double dropout    = 0.2;        // dropout rate (probability of dropping)

    // Training
    int    epochs     = 20;         // training epochs
    int    batch_size = 32;         // mini-batch size
    int    seed       = 42;         // RNG seed for reproducibility
};

// ── Evaluation result bundle ──────────────────────────────────────────────────
struct EvalResult {
    double accuracy   = 0.0;
    double avg_loss   = 0.0;
    int    correct    = 0;
    int    total      = 0;
};

// ── Batch Normalization parameters for one layer ──────────────────────────────
struct BNParams {
    Matrix gamma;       // scale parameter  (n x 1), init = 1
    Matrix beta;        // shift parameter  (n x 1), init = 0

    // Running statistics for inference (exponential moving average)
    Matrix running_mean;    // (n x 1)
    Matrix running_var;     // (n x 1)

    // Adam state for gamma and beta
    Matrix m_gamma, v_gamma;    // first/second moment for gamma
    Matrix m_beta,  v_beta;     // first/second moment for beta
};

// ── Network class ─────────────────────────────────────────────────────────────
class Network {
public:
    // Construct with layer sizes, e.g. {784, 1024, 512, 10}
    explicit Network(std::vector<int> layer_sizes,
                     const HyperParams& hp = HyperParams{});

    // ── Training ──────────────────────────────────────────────────────────────

    // Train for one epoch on the full training set (shuffled into mini-batches)
    double train_epoch(const std::vector<Matrix>& X,
                       const std::vector<Matrix>& Y);

    // Full training loop — trains for hp_.epochs and prints progress
    void train(const std::vector<Matrix>& X_train,
               const std::vector<Matrix>& Y_train,
               const std::vector<Matrix>& X_val,
               const std::vector<Matrix>& Y_val,
               const std::vector<int>&    Y_val_raw);

    // ── Inference ─────────────────────────────────────────────────────────────
    Matrix  predict(const Matrix& x) const;          // returns softmax output
    int     classify(const Matrix& x) const;          // returns argmax class
    EvalResult evaluate(const std::vector<Matrix>& X,
                        const std::vector<int>&    Y_raw) const;

    // ── Serialisation (plain text, one value per line) ────────────────────────
    void save(const std::string& path) const;
    void load(const std::string& path);

private:
    // ── Architecture ──────────────────────────────────────────────────────────
    std::vector<int>    sizes_;          // e.g. {784, 1024, 512, 10}
    int                 L_;              // number of weight layers = sizes_.size()-1

    // ── Parameters (0-indexed: W_[0] connects layer 0→1, etc.) ──────────────
    std::vector<Matrix> W_;              // W_[l]  shape: (sizes[l+1], sizes[l])
    std::vector<Matrix> b_;              // b_[l]  shape: (sizes[l+1], 1)

    // ── Batch Normalization (only for hidden layers: 0 .. L-2) ───────────────
    std::vector<BNParams> bn_;           // bn_[l] for hidden layer l

    // ── Adam optimizer state ──────────────────────────────────────────────────
    std::vector<Matrix> m_W_, v_W_;      // first/second moment for weights
    std::vector<Matrix> m_b_, v_b_;      // first/second moment for biases
    int adam_t_ = 0;                     // Adam timestep counter

    // ── Hyper-parameters ──────────────────────────────────────────────────────
    HyperParams hp_;

    // ── RNG ───────────────────────────────────────────────────────────────────
    mutable std::mt19937 rng_;

    // ── Training state ────────────────────────────────────────────────────────
    bool training_ = false;              // controls dropout & BN behavior

    // ── Internal methods ──────────────────────────────────────────────────────

    // Forward pass cache
    struct ForwardCache {
        std::vector<Matrix> z;          // pre-activations z[l] = W[l]*a[l-1] + b[l]
        std::vector<Matrix> a;          // activations a[l] = act(z[l]) or act(bn(z[l]))
        std::vector<Matrix> z_bn;       // post-BN pre-activation (before ReLU), hidden only
        std::vector<Matrix> z_hat;      // normalized z (for BN backward), hidden only
        std::vector<Matrix> bn_mean;    // mini-batch mean, hidden only
        std::vector<Matrix> bn_var;     // mini-batch variance, hidden only
        std::vector<Matrix> dropout_mask; // dropout masks for hidden layers
    };

    // Forward pass (training = true uses batch stats + dropout)
    ForwardCache forward(const Matrix& x) const;

    // Backpropagation — returns (∇W, ∇b, ∇gamma, ∇beta) for a single sample
    // Note: For efficiency, we do mini-batch forward then per-sample backprop
    struct Gradients {
        std::vector<Matrix> dW;
        std::vector<Matrix> db;
        std::vector<Matrix> dgamma;   // BN scale gradients (hidden layers only)
        std::vector<Matrix> dbeta;    // BN shift gradients (hidden layers only)
    };
    Gradients backprop(const Matrix& x, const Matrix& y) const;

    // Update weights using Adam optimizer
    void update_params(const Gradients& grads, int batch_size);

    // ── Activation functions ──────────────────────────────────────────────────
    static Matrix relu(const Matrix& z);               // element-wise ReLU
    static Matrix relu_prime(const Matrix& z);         // element-wise ReLU derivative
    static Matrix softmax(const Matrix& z);            // softmax for output layer

    // Cross-entropy loss for a single sample
    static double cross_entropy(const Matrix& a_out, const Matrix& y);
};
