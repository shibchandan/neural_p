// =============================================================================
// network.cpp  —  Model D: Wide + Batch Norm implementation
// =============================================================================

#include "network.h"
#include <iostream>
#include <iomanip>
#include <fstream>
#include <stdexcept>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cassert>
#include <chrono>

using namespace std;

// ── Constructor ──────────────────────────────────────────────────────────────
Network::Network(vector<int> layer_sizes, const HyperParams& hp)
    : sizes_(move(layer_sizes)), L_(static_cast<int>(sizes_.size()) - 1),
      hp_(hp), rng_(hp.seed)
{
    if (sizes_.size() < 2)
        throw invalid_argument("Need at least 2 layer sizes.");

    for (int l = 0; l < L_; ++l) {
        // He (Kaiming) Normal init for weights
        W_.push_back(Matrix::he_normal(sizes_[l+1], sizes_[l], rng_));
        b_.push_back(Matrix::zeros(sizes_[l+1], 1));

        // Adam accumulators
        m_W_.push_back(Matrix::zeros(sizes_[l+1], sizes_[l]));
        v_W_.push_back(Matrix::zeros(sizes_[l+1], sizes_[l]));
        m_b_.push_back(Matrix::zeros(sizes_[l+1], 1));
        v_b_.push_back(Matrix::zeros(sizes_[l+1], 1));
    }

    // Batch Norm params for hidden layers only (0 .. L-2)
    for (int l = 0; l < L_ - 1; ++l) {
        BNParams p;
        int n = sizes_[l+1];
        p.gamma = Matrix::ones(n, 1);
        p.beta  = Matrix::zeros(n, 1);
        p.running_mean = Matrix::zeros(n, 1);
        p.running_var  = Matrix::ones(n, 1);
        p.m_gamma = Matrix::zeros(n, 1);
        p.v_gamma = Matrix::zeros(n, 1);
        p.m_beta  = Matrix::zeros(n, 1);
        p.v_beta  = Matrix::zeros(n, 1);
        bn_.push_back(p);
    }

    cout << "Network initialised (Model D — Wide + Batch Norm):\n";
    for (int l = 0; l <= L_; ++l) {
        cout << "  Layer " << l << ": " << sizes_[l] << " neurons";
        if (l < L_)
            cout << "  ->  W[" << l << "] = (" << sizes_[l+1] << " x " << sizes_[l] << ")";
        cout << "\n";
    }
    cout << "  Activation (hidden): ReLU\n"
         << "  Activation (output): Softmax\n"
         << "  Normalization:       Batch Normalization\n"
         << "  Optimizer:           Adam (lr=" << hp_.lr
         << ", b1=" << hp_.beta1 << ", b2=" << hp_.beta2 << ")\n"
         << "  Regularization:      Dropout (rate=" << hp_.dropout << ")\n"
         << "  Weight Init:         He (Kaiming) Normal\n"
         << "  Batch size:          " << hp_.batch_size << "\n"
         << "  Epochs:              " << hp_.epochs << "\n\n";
}

// ── Activation functions ─────────────────────────────────────────────────────
Matrix Network::relu(const Matrix& z) {
    return z.apply([](double v){ return v > 0.0 ? v : 0.0; });
}

Matrix Network::relu_prime(const Matrix& z) {
    return z.apply([](double v){ return v > 0.0 ? 1.0 : 0.0; });
}

Matrix Network::softmax(const Matrix& z) {
    assert(z.cols == 1);
    double mx = *max_element(z.data.begin(), z.data.end());
    Matrix e = z.apply([mx](double v){ return exp(v - mx); });
    double s = e.sum();
    return e * (1.0 / s);
}

double Network::cross_entropy(const Matrix& a_out, const Matrix& y) {
    assert(a_out.rows == y.rows && a_out.cols == 1 && y.cols == 1);
    double loss = 0.0;
    for (int j = 0; j < a_out.rows; ++j) {
        double a = max(a_out.at(j, 0), 1e-12);
        loss -= y.at(j, 0) * log(a);
    }
    return loss;
}

// ── Forward pass ─────────────────────────────────────────────────────────────
Network::ForwardCache Network::forward(const Matrix& x) const {
    ForwardCache cache;
    cache.z.resize(L_);
    cache.a.resize(L_);
    cache.z_bn.resize(L_ - 1);
    cache.z_hat.resize(L_ - 1);
    cache.bn_mean.resize(L_ - 1);
    cache.bn_var.resize(L_ - 1);
    cache.dropout_mask.resize(L_ - 1);

    const Matrix* prev_a = &x;

    for (int l = 0; l < L_; ++l) {
        cache.z[l] = W_[l].dot(*prev_a) + b_[l];

        if (l < L_ - 1) {
            // Hidden layer: BN -> ReLU -> Dropout
            int n = sizes_[l+1];
            const double bn_eps = 1e-5;

            if (training_) {
                // Use instance stats (single sample BN approximation during per-sample fwd)
                // mean = z, var = 0 => z_hat = 0 => output = beta
                // For single-sample, we use running stats even in training for forward,
                // but accumulate stats in train_epoch via batch processing
                // Actually for single-sample backprop, we use running stats
                cache.bn_mean[l] = bn_[l].running_mean;
                cache.bn_var[l]  = bn_[l].running_var;
            } else {
                cache.bn_mean[l] = bn_[l].running_mean;
                cache.bn_var[l]  = bn_[l].running_var;
            }

            // Normalize: z_hat = (z - mean) / sqrt(var + eps)
            Matrix z_centered = cache.z[l] - cache.bn_mean[l];
            Matrix std_inv(n, 1);
            for (int i = 0; i < n; ++i)
                std_inv.at(i, 0) = 1.0 / sqrt(cache.bn_var[l].at(i, 0) + bn_eps);

            cache.z_hat[l] = z_centered.hadamard(std_inv);

            // Scale and shift: z_bn = gamma * z_hat + beta
            cache.z_bn[l] = bn_[l].gamma.hadamard(cache.z_hat[l]) + bn_[l].beta;

            // ReLU
            cache.a[l] = relu(cache.z_bn[l]);

            // Dropout (training only)
            if (training_) {
                Matrix mask(n, 1);
                uniform_real_distribution<double> dist(0.0, 1.0);
                for (int i = 0; i < n; ++i)
                    mask.at(i, 0) = (dist(rng_) >= hp_.dropout) ? (1.0 / (1.0 - hp_.dropout)) : 0.0;
                cache.dropout_mask[l] = mask;
                cache.a[l] = cache.a[l].hadamard(mask);
            }
        } else {
            // Output layer: Softmax (no BN, no dropout)
            cache.a[l] = softmax(cache.z[l]);
        }

        prev_a = &cache.a[l];
    }

    return cache;
}

// ── Backpropagation ──────────────────────────────────────────────────────────
Network::Gradients Network::backprop(const Matrix& x, const Matrix& y) const {
    ForwardCache cache = forward(x);

    Gradients grads;
    grads.dW.resize(L_);
    grads.db.resize(L_);
    grads.dgamma.resize(L_ - 1);
    grads.dbeta.resize(L_ - 1);

    for (int l = 0; l < L_; ++l) {
        grads.dW[l] = Matrix::zeros(W_[l].rows, W_[l].cols);
        grads.db[l] = Matrix::zeros(b_[l].rows, 1);
    }
    for (int l = 0; l < L_ - 1; ++l) {
        grads.dgamma[l] = Matrix::zeros(sizes_[l+1], 1);
        grads.dbeta[l]  = Matrix::zeros(sizes_[l+1], 1);
    }

    // BP1: delta at output = a - y (cross-entropy + softmax)
    Matrix delta = cache.a[L_-1] - y;
    grads.db[L_-1] = delta;
    const Matrix& a_prev_out = (L_-1 == 0) ? x : cache.a[L_-2];
    grads.dW[L_-1] = delta.dot(a_prev_out.T());

    // BP2: backprop through hidden layers
    for (int l = L_-2; l >= 0; --l) {
        // Propagate through weights of next layer
        Matrix Wt_delta = W_[l+1].T().dot(delta);

        // Through dropout
        if (training_ && cache.dropout_mask[l].rows > 0) {
            Wt_delta = Wt_delta.hadamard(cache.dropout_mask[l]);
        }

        // Through ReLU
        Matrix relu_grad = relu_prime(cache.z_bn[l]);
        Matrix d_zbn = Wt_delta.hadamard(relu_grad);

        // Through Batch Norm: d_zbn is gradient w.r.t. z_bn
        // dgamma = d_zbn * z_hat, dbeta = d_zbn
        grads.dgamma[l] = d_zbn.hadamard(cache.z_hat[l]);
        grads.dbeta[l]  = d_zbn;

        // Gradient through BN normalization (simplified for single sample using running stats)
        int n = sizes_[l+1];
        const double bn_eps = 1e-5;
        Matrix std_inv(n, 1);
        for (int i = 0; i < n; ++i)
            std_inv.at(i, 0) = 1.0 / sqrt(cache.bn_var[l].at(i, 0) + bn_eps);

        // dz = d_zbn * gamma * std_inv (simplified for single-sample)
        delta = d_zbn.hadamard(bn_[l].gamma).hadamard(std_inv);

        // BP3 & BP4
        grads.db[l] = delta;
        const Matrix& a_prev = (l == 0) ? x : cache.a[l-1];
        grads.dW[l] = delta.dot(a_prev.T());
    }

    return grads;
}

// ── Adam parameter update ────────────────────────────────────────────────────
void Network::update_params(const Gradients& grads, int batch_size) {
    double inv_m = 1.0 / batch_size;
    adam_t_++;
    double lr_t = hp_.lr * sqrt(1.0 - pow(hp_.beta2, adam_t_))
                         / (1.0 - pow(hp_.beta1, adam_t_));

    for (int l = 0; l < L_; ++l) {
        // Average gradients
        Matrix g_W = grads.dW[l] * inv_m;
        Matrix g_b = grads.db[l] * inv_m;

        // Adam for weights
        m_W_[l] = m_W_[l] * hp_.beta1 + g_W * (1.0 - hp_.beta1);
        v_W_[l] = v_W_[l] * hp_.beta2 + g_W.hadamard(g_W) * (1.0 - hp_.beta2);
        Matrix step_W = m_W_[l].hadamard(v_W_[l].inv_sqrt_elem(hp_.eps)) * lr_t;
        W_[l] = W_[l] - step_W;

        // Adam for biases
        m_b_[l] = m_b_[l] * hp_.beta1 + g_b * (1.0 - hp_.beta1);
        v_b_[l] = v_b_[l] * hp_.beta2 + g_b.hadamard(g_b) * (1.0 - hp_.beta2);
        Matrix step_b = m_b_[l].hadamard(v_b_[l].inv_sqrt_elem(hp_.eps)) * lr_t;
        b_[l] = b_[l] - step_b;
    }

    // Adam for BN params
    for (int l = 0; l < L_ - 1; ++l) {
        Matrix g_gamma = grads.dgamma[l] * inv_m;
        Matrix g_beta  = grads.dbeta[l]  * inv_m;

        bn_[l].m_gamma = bn_[l].m_gamma * hp_.beta1 + g_gamma * (1.0 - hp_.beta1);
        bn_[l].v_gamma = bn_[l].v_gamma * hp_.beta2 + g_gamma.hadamard(g_gamma) * (1.0 - hp_.beta2);
        Matrix step_g = bn_[l].m_gamma.hadamard(bn_[l].v_gamma.inv_sqrt_elem(hp_.eps)) * lr_t;
        bn_[l].gamma = bn_[l].gamma - step_g;

        bn_[l].m_beta = bn_[l].m_beta * hp_.beta1 + g_beta * (1.0 - hp_.beta1);
        bn_[l].v_beta = bn_[l].v_beta * hp_.beta2 + g_beta.hadamard(g_beta) * (1.0 - hp_.beta2);
        Matrix step_bt = bn_[l].m_beta.hadamard(bn_[l].v_beta.inv_sqrt_elem(hp_.eps)) * lr_t;
        bn_[l].beta = bn_[l].beta - step_bt;
    }
}

// ── Train one epoch ──────────────────────────────────────────────────────────
double Network::train_epoch(const vector<Matrix>& X, const vector<Matrix>& Y) {
    int n = static_cast<int>(X.size());
    vector<int> idx(n);
    iota(idx.begin(), idx.end(), 0);
    shuffle(idx.begin(), idx.end(), rng_);

    training_ = true;
    double total_loss = 0.0;
    int n_batches = 0;

    for (int start = 0; start < n; start += hp_.batch_size) {
        int end = min(start + hp_.batch_size, n);
        int m = end - start;

        // Update running BN statistics using batch stats
        for (int l = 0; l < L_ - 1; ++l) {
            int sz = sizes_[l+1];
            Matrix batch_mean = Matrix::zeros(sz, 1);
            Matrix batch_var  = Matrix::zeros(sz, 1);

            // Compute batch mean of pre-activations
            vector<Matrix> z_batch(m);
            for (int i = 0; i < m; ++i) {
                int k = idx[start + i];
                const Matrix* prev = &X[k];
                // Compute z for this layer by forward through previous layers
                Matrix a = *prev;
                for (int ll = 0; ll < l; ++ll) {
                    Matrix z = W_[ll].dot(a) + b_[ll];
                    // BN
                    int nn = sizes_[ll+1];
                    const double bn_eps = 1e-5;
                    Matrix std_inv(nn, 1);
                    for (int j = 0; j < nn; ++j)
                        std_inv.at(j,0) = 1.0 / sqrt(bn_[ll].running_var.at(j,0) + bn_eps);
                    Matrix z_hat = (z - bn_[ll].running_mean).hadamard(std_inv);
                    Matrix z_bn = bn_[ll].gamma.hadamard(z_hat) + bn_[ll].beta;
                    a = relu(z_bn);
                    // No dropout for stats computation
                }
                z_batch[i] = W_[l].dot(a) + b_[l];
                batch_mean += z_batch[i];
            }
            batch_mean = batch_mean * (1.0 / m);

            for (int i = 0; i < m; ++i) {
                Matrix diff = z_batch[i] - batch_mean;
                batch_var += diff.hadamard(diff);
            }
            batch_var = batch_var * (1.0 / m);

            // Exponential moving average
            double momentum = 0.1;
            bn_[l].running_mean = bn_[l].running_mean * (1.0 - momentum) + batch_mean * momentum;
            bn_[l].running_var  = bn_[l].running_var  * (1.0 - momentum) + batch_var  * momentum;
        }

        // Accumulate gradients
        Gradients sum_grads;
        sum_grads.dW.resize(L_);
        sum_grads.db.resize(L_);
        sum_grads.dgamma.resize(L_ - 1);
        sum_grads.dbeta.resize(L_ - 1);
        for (int l = 0; l < L_; ++l) {
            sum_grads.dW[l] = Matrix::zeros(W_[l].rows, W_[l].cols);
            sum_grads.db[l] = Matrix::zeros(b_[l].rows, 1);
        }
        for (int l = 0; l < L_ - 1; ++l) {
            sum_grads.dgamma[l] = Matrix::zeros(sizes_[l+1], 1);
            sum_grads.dbeta[l]  = Matrix::zeros(sizes_[l+1], 1);
        }

        double batch_loss = 0.0;
        for (int i = start; i < end; ++i) {
            int k = idx[i];
            Gradients g = backprop(X[k], Y[k]);
            for (int l = 0; l < L_; ++l) {
                sum_grads.dW[l] += g.dW[l];
                sum_grads.db[l] += g.db[l];
            }
            for (int l = 0; l < L_ - 1; ++l) {
                sum_grads.dgamma[l] += g.dgamma[l];
                sum_grads.dbeta[l]  += g.dbeta[l];
            }

            ForwardCache fc = forward(X[k]);
            batch_loss += cross_entropy(fc.a[L_-1], Y[k]);
        }

        total_loss += batch_loss / m;
        ++n_batches;
        update_params(sum_grads, m);
    }

    training_ = false;
    return total_loss / n_batches;
}

// ── Full training loop ───────────────────────────────────────────────────────
void Network::train(const vector<Matrix>& X_train, const vector<Matrix>& Y_train,
                    const vector<Matrix>& X_val, const vector<Matrix>& Y_val,
                    const vector<int>& Y_val_raw) {
    (void)Y_val;
    int n_train = static_cast<int>(X_train.size());

    cout << string(72, '=') << "\n"
         << "  Training  (n=" << n_train << ", val=" << X_val.size() << ")\n"
         << string(72, '=') << "\n";
    cout << left << setw(8) << "Epoch" << setw(14) << "Train Loss"
         << setw(14) << "Val Acc" << setw(14) << "Val Loss" << "Time\n"
         << string(72, '-') << "\n";

    double best_val_acc = 0.0;

    for (int epoch = 1; epoch <= hp_.epochs; ++epoch) {
        auto t0 = chrono::steady_clock::now();
        double train_loss = train_epoch(X_train, Y_train);
        auto t1 = chrono::steady_clock::now();
        double secs = chrono::duration<double>(t1 - t0).count();

        EvalResult val = evaluate(X_val, Y_val_raw);
        if (val.accuracy > best_val_acc) best_val_acc = val.accuracy;

        cout << left << setw(8) << epoch
             << setw(14) << fixed << setprecision(4) << train_loss
             << setw(14) << fixed << setprecision(2) << val.accuracy * 100.0 << "%"
             << setw(14) << fixed << setprecision(4) << val.avg_loss
             << fixed << setprecision(1) << secs << "s\n";
    }

    cout << string(72, '-') << "\n"
         << "  Best validation accuracy: "
         << fixed << setprecision(2) << best_val_acc * 100.0 << "%\n"
         << string(72, '=') << "\n\n";
}

// ── Inference ────────────────────────────────────────────────────────────────
Matrix Network::predict(const Matrix& x) const {
    return forward(x).a[L_-1];
}

int Network::classify(const Matrix& x) const {
    return predict(x).argmax();
}

EvalResult Network::evaluate(const vector<Matrix>& X, const vector<int>& Y_raw) const {
    EvalResult res;
    res.total = static_cast<int>(X.size());
    for (int i = 0; i < res.total; ++i) {
        ForwardCache fc = forward(X[i]);
        int pred = fc.a[L_-1].argmax();
        if (pred == Y_raw[i]) ++res.correct;
        Matrix y_hot(sizes_.back(), 1, 0.0);
        y_hot.at(Y_raw[i], 0) = 1.0;
        res.avg_loss += cross_entropy(fc.a[L_-1], y_hot);
    }
    res.accuracy = static_cast<double>(res.correct) / res.total;
    res.avg_loss /= res.total;
    return res;
}

// ── Save / Load ──────────────────────────────────────────────────────────────
void Network::save(const string& path) const {
    ofstream f(path);
    if (!f) throw runtime_error("Cannot open for writing: " + path);
    f << setprecision(17);
    f << sizes_.size() << "\n";
    for (int s : sizes_) f << s << " ";
    f << "\n";

    for (int l = 0; l < L_; ++l) {
        for (double v : W_[l].data) f << v << "\n";
        for (double v : b_[l].data) f << v << "\n";
    }
    // Save BN params
    for (int l = 0; l < L_ - 1; ++l) {
        for (double v : bn_[l].gamma.data) f << v << "\n";
        for (double v : bn_[l].beta.data)  f << v << "\n";
        for (double v : bn_[l].running_mean.data) f << v << "\n";
        for (double v : bn_[l].running_var.data)  f << v << "\n";
    }
    cout << "Model saved to: " << path << "\n";
}

void Network::load(const string& path) {
    ifstream f(path);
    if (!f) throw runtime_error("Cannot open: " + path);
    size_t n_layers;
    f >> n_layers;
    sizes_.resize(n_layers);
    for (auto& s : sizes_) f >> s;
    L_ = static_cast<int>(n_layers) - 1;

    W_.resize(L_); b_.resize(L_);
    m_W_.resize(L_); v_W_.resize(L_);
    m_b_.resize(L_); v_b_.resize(L_);

    for (int l = 0; l < L_; ++l) {
        W_[l] = Matrix::zeros(sizes_[l+1], sizes_[l]);
        b_[l] = Matrix::zeros(sizes_[l+1], 1);
        m_W_[l] = Matrix::zeros(sizes_[l+1], sizes_[l]);
        v_W_[l] = Matrix::zeros(sizes_[l+1], sizes_[l]);
        m_b_[l] = Matrix::zeros(sizes_[l+1], 1);
        v_b_[l] = Matrix::zeros(sizes_[l+1], 1);
        for (double& v : W_[l].data) f >> v;
        for (double& v : b_[l].data) f >> v;
    }

    bn_.resize(L_ - 1);
    for (int l = 0; l < L_ - 1; ++l) {
        int n = sizes_[l+1];
        bn_[l].gamma = Matrix::zeros(n, 1);
        bn_[l].beta  = Matrix::zeros(n, 1);
        bn_[l].running_mean = Matrix::zeros(n, 1);
        bn_[l].running_var  = Matrix::zeros(n, 1);
        bn_[l].m_gamma = Matrix::zeros(n, 1);
        bn_[l].v_gamma = Matrix::zeros(n, 1);
        bn_[l].m_beta  = Matrix::zeros(n, 1);
        bn_[l].v_beta  = Matrix::zeros(n, 1);

        for (double& v : bn_[l].gamma.data) f >> v;
        for (double& v : bn_[l].beta.data)  f >> v;
        for (double& v : bn_[l].running_mean.data) f >> v;
        for (double& v : bn_[l].running_var.data)  f >> v;
    }

    cout << "Model loaded from: " << path << "\n";
}
