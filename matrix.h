#pragma once
// =============================================================================
// matrix.h  —  Column-vector-first Matrix class
//
// Design note: we represent every activation vector as a (n x 1) Matrix.
// This lets the mathematical equations map directly to code:
//   z^l = W^l * a^(l-1) + b^l   becomes   z[l] = W[l].dot(a[l-1]) + b[l]
// =============================================================================

#include <vector>
#include <functional>
#include <cassert>
#include <cmath>
#include <random>
#include <stdexcept>
#include <iostream>
#include <iomanip>
#include <string>
#include <algorithm>
#include <numeric>

class Matrix {
public:
    int rows, cols;
    std::vector<double> data;   // row-major flat storage

    // Constructors
    Matrix() : rows(0), cols(0) {}

    Matrix(int r, int c, double val = 0.0)
        : rows(r), cols(c), data(static_cast<size_t>(r) * c, val) {}

    // Element access
    inline double& at(int r, int c)             { return data[r * cols + c]; }
    inline const double& at(int r, int c) const { return data[r * cols + c]; }

    //  Arithmetic
    Matrix operator+(const Matrix& o) const {
        assert(rows == o.rows && cols == o.cols);
        Matrix res(rows, cols);
        for (int i = 0; i < rows * cols; ++i) res.data[i] = data[i] + o.data[i];
        return res;
    }

    Matrix operator-(const Matrix& o) const {
        assert(rows == o.rows && cols == o.cols);
        Matrix res(rows, cols);
        for (int i = 0; i < rows * cols; ++i) res.data[i] = data[i] - o.data[i];
        return res;
    }

    Matrix& operator+=(const Matrix& o) {
        assert(rows == o.rows && cols == o.cols);
        for (int i = 0; i < rows * cols; ++i) data[i] += o.data[i];
        return *this;
    }

    Matrix& operator-=(const Matrix& o) {
        assert(rows == o.rows && cols == o.cols);
        for (int i = 0; i < rows * cols; ++i) data[i] -= o.data[i];
        return *this;
    }

    Matrix operator*(double s) const {
        Matrix res(rows, cols);
        for (int i = 0; i < rows * cols; ++i) res.data[i] = data[i] * s;
        return res;
    }

    Matrix operator/(double s) const {
        Matrix res(rows, cols);
        for (int i = 0; i < rows * cols; ++i) res.data[i] = data[i] / s;
        return res;
    }

    //  Matrix multiply: (this) x (o)
    Matrix dot(const Matrix& o) const {
        assert(cols == o.rows);
        Matrix res(rows, o.cols, 0.0);
        for (int i = 0; i < rows; ++i)
            for (int k = 0; k < cols; ++k) {
                double val = at(i, k);
                for (int j = 0; j < o.cols; ++j)
                    res.at(i, j) += val * o.at(k, j);
            }
        return res;
    }

    //  Hadamard (element-wise) product: ⊙
    Matrix hadamard(const Matrix& o) const {
        assert(rows == o.rows && cols == o.cols);
        Matrix res(rows, cols);
        for (int i = 0; i < rows * cols; ++i) res.data[i] = data[i] * o.data[i];
        return res;
    }

    // Element-wise division
    Matrix elem_div(const Matrix& o) const {
        assert(rows == o.rows && cols == o.cols);
        Matrix res(rows, cols);
        for (int i = 0; i < rows * cols; ++i) res.data[i] = data[i] / o.data[i];
        return res;
    }

    //  Transpose
    Matrix T() const {
        Matrix res(cols, rows);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j)
                res.at(j, i) = at(i, j);
        return res;
    }

    //  Apply an element-wise function
    Matrix apply(std::function<double(double)> f) const {
        Matrix res(rows, cols);
        for (int i = 0; i < rows * cols; ++i) res.data[i] = f(data[i]);
        return res;
    }

    //  Element-wise sqrt
    Matrix sqrt_elem() const {
        return apply([](double x){ return std::sqrt(x); });
    }

    // Element-wise 1 / (sqrt(x) + eps)  — used by Adam
    Matrix inv_sqrt_elem(double eps = 1e-8) const {
        return apply([eps](double x){ return 1.0 / (std::sqrt(x) + eps); });
    }

    // Element-wise multiply (alias for hadamard)
    Matrix elem_mul(const Matrix& o) const { return hadamard(o); }

    // ── Utilities
    void zero() { std::fill(data.begin(), data.end(), 0.0); }

    int argmax() const {
        assert(cols == 1);
        return static_cast<int>(
            std::max_element(data.begin(), data.end()) - data.begin());
    }

    double sum() const {
        return std::accumulate(data.begin(), data.end(), 0.0);
    }

    // Static constructors

    // He (Kaiming) Normal initialisation:  N(0, sqrt(2 / fan_in))
    // Optimal for ReLU activations (Kaiming He et al., 2015)
    static Matrix he_normal(int r, int c, std::mt19937& rng) {
        double stddev = std::sqrt(2.0 / c);   // c = fan_in (cols = input size)
        std::normal_distribution<double> dist(0.0, stddev);
        Matrix m(r, c);
        for (auto& v : m.data) v = dist(rng);
        return m;
    }

    // Xavier (Glorot) uniform initialisation (kept for compatibility)
    static Matrix xavier_uniform(int r, int c, std::mt19937& rng) {
        double limit = std::sqrt(6.0 / (r + c));
        std::uniform_real_distribution<double> dist(-limit, limit);
        Matrix m(r, c);
        for (auto& v : m.data) v = dist(rng);
        return m;
    }

    static Matrix zeros(int r, int c) { return Matrix(r, c, 0.0); }
    static Matrix ones(int r, int c)  { return Matrix(r, c, 1.0); }

    //  Debug print
    void print(const std::string& label = "", int max_r = 4, int max_c = 6) const {
        if (!label.empty())
            std::cout << label << "  [" << rows << " x " << cols << "]\n";
        for (int i = 0; i < std::min(rows, max_r); ++i) {
            std::cout << "  ";
            for (int j = 0; j < std::min(cols, max_c); ++j)
                std::cout << std::setw(10) << std::fixed << std::setprecision(5) << at(i, j);
            if (cols > max_c) std::cout << "  ...";
            std::cout << "\n";
        }
        if (rows > max_r) std::cout << "  ...\n";
    }
};

// Free-function scalar * matrix
inline Matrix operator*(double s, const Matrix& m) { return m * s; }
