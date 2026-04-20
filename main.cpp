// =============================================================================
// main.cpp  —  Model D training driver
//
// Usage:
//   ./model_d <mnist_dir>
//
// Example:
//   ./model_d ./data/
// =============================================================================

#include <iostream>
#include <string>
#include <vector>
#include <cassert>
#include <iomanip>
#include <algorithm>

using namespace std;

#include "matrix.h"
#include "mnist_loader.h"
#include "network.h"

//
// Print per-class metrics (precision, recall, F1)
//
void print_per_class_metrics(const Network& net,
                              const vector<Matrix>& X,
                              const vector<int>& Y_raw) {
    int n = static_cast<int>(X.size());
    vector<int> tp(10,0), fp(10,0), fn(10,0);

    for (int i = 0; i < n; ++i) {
        int pred  = net.classify(X[i]);
        int label = Y_raw[i];
        if (pred == label)          ++tp[label];
        else { ++fp[pred]; ++fn[label]; }
    }

    cout << "\nPer-class metrics:\n"
         << string(62, '-') << "\n"
         << left
         << setw(8) << "Digit"
         << setw(12) << "Precision"
         << setw(12) << "Recall"
         << setw(12) << "F1"
         << setw(8)  << "Support"
         << "\n" << string(62, '-') << "\n";

    double macro_p = 0, macro_r = 0, macro_f1 = 0;
    for (int c = 0; c < 10; ++c) {
        double p  = (tp[c] + fp[c]) > 0 ? double(tp[c]) / (tp[c] + fp[c]) : 0.0;
        double r  = (tp[c] + fn[c]) > 0 ? double(tp[c]) / (tp[c] + fn[c]) : 0.0;
        double f1 = (p + r) > 0 ? 2.0 * p * r / (p + r) : 0.0;
        cout << left
             << setw(8) << c
             << setw(12) << fixed << setprecision(4) << p
             << setw(12) << r
             << setw(12) << f1
             << setw(8)  << (tp[c] + fn[c])
             << "\n";
        macro_p += p; macro_r += r; macro_f1 += f1;
    }

    cout << string(62, '-') << "\n"
         << left
         << setw(8) << "Macro"
         << setw(12) << fixed << setprecision(4) << macro_p/10
         << setw(12) << macro_r/10
         << setw(12) << macro_f1/10
         << "\n\n";
}

//
// Main
//
int main(int argc, char* argv[]) {
    string data_dir = "./data/";
    if (argc >= 2) data_dir = argv[1];
    if (data_dir.back() != '/') data_dir += '/';

    //  Load data
    cout << "Loading MNIST from: " << data_dir << "\n";
    MNISTData train, test;
    try {
        cout << "  Train set: ";
        train = load_mnist(data_dir + "train-images-idx3-ubyte",
                           data_dir + "train-labels-idx1-ubyte");
        cout << "  Test  set: ";
        test  = load_mnist(data_dir + "t10k-images-idx3-ubyte",
                           data_dir + "t10k-labels-idx1-ubyte");
    } catch (const exception& e) {
        cerr << "ERROR: " << e.what() << "\n"
             << "Make sure MNIST binary files are in: " << data_dir << "\n";
        return 1;
    }
    cout << "\n";

    // ---- Model D hyper-parameters ----------------
    //   Architecture:   784 -> 1024 -> 512 -> 10
    //   Activation:     ReLU (hidden),  Softmax (output)
    //   Optimizer:      Adam (lr=0.0005, b1=0.9, b2=0.999)
    //   Normalization:  Batch Normalization
    //   Regularization: Dropout (rate=0.2)
    //   Weight init:    He (Kaiming) Normal
    //   Batch size:     32
    //   Epochs:         20
    // --------------------------------------------------
    HyperParams hp;
    hp.lr         = 0.0005;
    hp.beta1      = 0.9;
    hp.beta2      = 0.999;
    hp.eps        = 1e-8;
    hp.dropout    = 0.2;
    hp.batch_size = 32;
    hp.epochs     = 20;
    hp.seed       = 42;

    //  Build network
    Network net({784, 1024, 512, 10}, hp);

    //  Train
    net.train(train.images, train.labels,
              test.images,  test.labels,
              test.raw_labels);

    //  Final test-set evaluation
    cout << "Final test-set evaluation:\n";
    EvalResult res = net.evaluate(test.images, test.raw_labels);
    cout << "  Accuracy : " << fixed << setprecision(2)
         << res.accuracy * 100.0 << "%  (" << res.correct << "/" << res.total << ")\n"
         << "  Avg Loss : " << setprecision(4) << res.avg_loss << "\n";

    // Per-class breakdown
    print_per_class_metrics(net, test.images, test.raw_labels);

    //  Save model
    net.save("model_d_weights.txt");

    // ── Verify serialisation ─────────────────────────────
    cout << "Verifying save/load...\n";
    Network net2({784, 1024, 512, 10}, hp);
    net2.load("model_d_weights.txt");
    EvalResult res2 = net2.evaluate(test.images, test.raw_labels);
    cout << "  Reloaded accuracy: "
         << fixed << setprecision(2) << res2.accuracy * 100.0 << "%\n";
    assert(abs(res.accuracy - res2.accuracy) < 1e-9 && "Save/load mismatch!");
    cout << "  Save/load verified OK.\n\n";

    return 0;
}
