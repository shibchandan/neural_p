#include <algorithm>
#include <array>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace std;

#include "matrix.h"
#include "mnist_loader.h"
#include "network.h"

namespace {

string default_data_dir(string s) {
    if (!s.empty() && s.back() != '/') s.push_back('/');
    return s;
}

void print_ascii_digit(const Matrix& img) {
    static const string ramp = " .:-=+*#%@";
    if (img.rows != 784 || img.cols != 1) {
        cout << "[cannot render image: expected 784x1, got "
             << img.rows << "x" << img.cols << "]\n";
        return;
    }

    cout << "28x28 image preview:\n";
    for (int r = 0; r < 28; ++r) {
        cout << "  ";
        for (int c = 0; c < 28; ++c) {
            double v = img.at(r * 28 + c, 0);
            v = clamp(v, 0.0, 1.0);
            size_t idx = static_cast<size_t>(v * (ramp.size() - 1) + 0.5);
            if (idx >= ramp.size()) idx = ramp.size() - 1;
            cout << ramp[idx] << ramp[idx];
        }
        cout << '\n';
    }
}

void print_probabilities(const Matrix& out) {
    static const array<const char*, 10> digits = {"0","1","2","3","4","5","6","7","8","9"};

    vector<pair<double, int>> ranked;
    ranked.reserve(10);
    for (int i = 0; i < 10; ++i) ranked.push_back({out.at(i, 0), i});
    sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });

    cout << "Class probabilities:\n";
    for (int i = 0; i < 10; ++i) {
        cout << "  digit " << digits[i] << " : "
             << fixed << setprecision(6) << out.at(i, 0) << '\n';
    }

    cout << "Top predictions:\n";
    for (int i = 0; i < 3; ++i) {
        cout << "  #" << (i + 1) << " digit " << ranked[i].second
             << " (p=" << fixed << setprecision(6) << ranked[i].first << ")\n";
    }
}

void show_sample(const Network& net,
                 const vector<Matrix>& images,
                 const vector<int>& labels,
                 int index) {
    const Matrix& x = images.at(index);
    int actual = labels.at(index);
    Matrix out = net.predict(x);
    int predicted = out.argmax();

    cout << "\n============================================================\n";
    cout << "Sample " << index << "\n";
    cout << "Actual label    : " << actual << '\n';
    cout << "Predicted label : " << predicted << '\n';
    cout << "Confidence      : " << fixed << setprecision(6)
         << out.at(predicted, 0) << '\n';
    cout << "Result          : " << (predicted == actual ? "CORRECT" : "WRONG") << '\n';

    print_ascii_digit(x);
    print_probabilities(out);
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        string data_dir   = (argc >= 2) ? default_data_dir(argv[1]) : "./data/";
        string model_path = (argc >= 3) ? argv[2] : "model_d_weights.txt";
        int show_n = (argc >= 4) ? max(1, stoi(argv[3])) : 5;

        cout << "Loading MNIST test data from: " << data_dir << '\n';
        MNISTData test = load_mnist(data_dir + "t10k-images-idx3-ubyte",
                                    data_dir + "t10k-labels-idx1-ubyte");

        cout << "Loading trained model from: " << model_path << '\n';
        Network net({784, 1024, 512, 10});
        net.load(model_path);

        EvalResult res = net.evaluate(test.images, test.raw_labels);
        cout << "\nOverall test accuracy: "
             << fixed << setprecision(2)
             << (res.accuracy * 100.0) << "%"
             << "  (" << res.correct << "/" << res.total << ")\n";
        cout << "Average loss        : " << setprecision(6) << res.avg_loss << '\n';

        cout << "\nShowing " << min(show_n, static_cast<int>(test.images.size()))
             << " example predictions...\n";
        for (int i = 0; i < show_n && i < static_cast<int>(test.images.size()); ++i) {
            show_sample(net, test.images, test.raw_labels, i);
        }

        return 0;
    } catch (const exception& e) {
        cerr << "ERROR: " << e.what() << '\n';
        cerr << "Usage: ./demo <mnist_dir> [model_path] [num_samples]\n";
        cerr << "Example: ./demo ./data/ model_d_weights.txt 5\n";
        return 1;
    }
}
