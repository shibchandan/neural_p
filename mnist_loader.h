#pragma once
// =============================================================================
// mnist_loader.h  —  Reads the original IDX binary MNIST files
//
// Expected files (download from http://yann.lecun.com/exdb/mnist/):
//   train-images-idx3-ubyte   (60 000 images, 28×28 pixels)
//   train-labels-idx1-ubyte   (60 000 labels, 0–9)
//   t10k-images-idx3-ubyte    (10 000 images)
//   t10k-labels-idx1-ubyte    (10 000 labels)
//
// Each image is returned as a (784 x 1) Matrix with values in [0, 1].
// Each label is returned as a (10 x 1) one-hot Matrix.
// =============================================================================

#include <fstream>
#include <vector>
#include <string>
#include <stdexcept>
#include <cstdint>
#include <iostream>
#include "matrix.h"

// ── Byte-swap helper (MNIST files are big-endian) ─────────────────────────────
static inline uint32_t read_big_endian(std::ifstream& f) {
    uint32_t val = 0;
    uint8_t  buf[4];
    f.read(reinterpret_cast<char*>(buf), 4);
    val = (uint32_t(buf[0]) << 24) | (uint32_t(buf[1]) << 16)
        | (uint32_t(buf[2]) <<  8) |  uint32_t(buf[3]);
    return val;
}

// ── Return type ───────────────────────────────────────────────────────────────
struct MNISTData {
    std::vector<Matrix> images;   // each: (784 x 1), values ∈ [0.0, 1.0]
    std::vector<Matrix> labels;   // each: (10 x 1), one-hot
    std::vector<int>    raw_labels; // integer 0–9 (for accuracy calculation)
};

// ── Main loader ───────────────────────────────────────────────────────────────
inline MNISTData load_mnist(const std::string& image_path,
                            const std::string& label_path) {
    // ── Images ────────────────────────────────────────────────────────────────
    std::ifstream img_f(image_path, std::ios::binary);
    if (!img_f)
        throw std::runtime_error("Cannot open: " + image_path);

    uint32_t magic = read_big_endian(img_f);
    if (magic != 2051)
        throw std::runtime_error("Bad magic number in images file: " + image_path);

    uint32_t n_images = read_big_endian(img_f);
    uint32_t n_rows   = read_big_endian(img_f);
    uint32_t n_cols   = read_big_endian(img_f);
    int n_pixels = static_cast<int>(n_rows * n_cols);  // 784

    std::cout << "  Loading " << n_images << " images  ("
              << n_rows << "x" << n_cols << " = " << n_pixels << " px)\n";

    // ── Labels ────────────────────────────────────────────────────────────────
    std::ifstream lbl_f(label_path, std::ios::binary);
    if (!lbl_f)
        throw std::runtime_error("Cannot open: " + label_path);

    uint32_t magic_l = read_big_endian(lbl_f);
    if (magic_l != 2049)
        throw std::runtime_error("Bad magic number in labels file: " + label_path);

    uint32_t n_labels = read_big_endian(lbl_f);
    if (n_labels != n_images)
        throw std::runtime_error("Image / label count mismatch");

    // ── Read ──────────────────────────────────────────────────────────────────
    MNISTData out;
    out.images.reserve(n_images);
    out.labels.reserve(n_images);
    out.raw_labels.reserve(n_images);

    std::vector<uint8_t> pixel_buf(n_pixels);

    for (uint32_t i = 0; i < n_images; ++i) {
        // Image → (784 x 1) normalised to [0, 1]
        img_f.read(reinterpret_cast<char*>(pixel_buf.data()), n_pixels);
        Matrix img(n_pixels, 1);
        for (int p = 0; p < n_pixels; ++p)
            img.at(p, 0) = pixel_buf[p] / 255.0;
        out.images.push_back(std::move(img));

        // Label → integer + one-hot (10 x 1)
        uint8_t lbl_byte = 0;
        lbl_f.read(reinterpret_cast<char*>(&lbl_byte), 1);
        int lbl = static_cast<int>(lbl_byte);
        out.raw_labels.push_back(lbl);

        Matrix one_hot(10, 1, 0.0);
        one_hot.at(lbl, 0) = 1.0;
        out.labels.push_back(std::move(one_hot));
    }

    return out;
}
