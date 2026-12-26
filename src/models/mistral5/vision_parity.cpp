// src/models/mistral5/vision_parity.cpp - the image encoder's rows for picture files, with the planar input they came from,
// as .npy files for tools/mistral5_vision_parity.py to hold against the torch reference: vision_parity PACK OUT_DIR IMAGE...
#include "basalt/platform/file.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/vision.hpp"

#include <chrono>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {
using namespace basalt::models::mistral5;

void save_npy(const std::string& path, const std::vector<float>& v, const std::vector<size_t>& shape) {
    std::string dims;
    for (size_t d : shape) dims += std::to_string(d) + ",";
    std::string h = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + dims + "), }";
    while ((h.size() + 11) % 64) h += ' ';
    h += '\n';
    std::ofstream o(path, std::ios::binary);
    o.write("\x93NUMPY\x01\x00", 8);
    const uint16_t n = (uint16_t) h.size();
    o.write((const char*) &n, 2);
    o.write(h.data(), (std::streamsize) h.size());
    o.write((const char*) v.data(), (std::streamsize) (v.size() * 4));
}

std::vector<uint8_t> slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: vision_parity PACK OUT_DIR IMAGE...\n");
        return 2;
    }
    Pack pack;
    std::string err;
    if (!open_pack(argv[1], pack, err)) return std::fprintf(stderr, "open: %s\n", err.c_str()), 1;
    const int fd = basalt::platform::open_fd_utf8(argv[1]);
    ImageEncoder enc, from_file;   // the weights held in RAM, and read from the pack for each picture: the same bits
    if (!enc.stage(pack, fd, true, err) || !from_file.stage(pack, fd, false, err)) return std::fprintf(stderr, "stage: %s\n", err.c_str()), 1;
    for (int i = 3; i < argc; ++i) {
        const std::vector<uint8_t> bytes = slurp(argv[i]);
        basalt::vision::Image img;
        std::string e;
        if (!basalt::vision::decode_image(bytes.data(), bytes.size(), img, e)) return std::fprintf(stderr, "%s: %s\n", argv[i], e.c_str()), 1;
        const ImagePlan p = plan_image(img.w, img.h, pack.geo.v_image);
        std::vector<float> planar, rows;
        preprocess(img, p, planar);
        std::vector<float> again;
        const auto t0 = std::chrono::steady_clock::now();
        if (!enc.run(planar, p, rows, e)) return std::fprintf(stderr, "run: %s\n", e.c_str()), 1;
        const auto t1 = std::chrono::steady_clock::now();
        if (!from_file.run(planar, p, again, e)) return std::fprintf(stderr, "run from the file: %s\n", e.c_str()), 1;
        const auto t2 = std::chrono::steady_clock::now();
        const bool same = again.size() == rows.size() && std::memcmp(again.data(), rows.data(), rows.size() * 4) == 0;
        std::printf("held %.0f ms, from the file %.0f ms, rows %s\n", std::chrono::duration<double, std::milli>(t1 - t0).count(),
                    std::chrono::duration<double, std::milli>(t2 - t1).count(), same ? "identical" : "DIFFER");
        if (!same) return 1;
        const std::string base = std::string(argv[2]) + "/img" + std::to_string(i - 3);
        save_npy(base + ".planar.npy", planar, {3, (size_t) p.h(), (size_t) p.w()});
        save_npy(base + ".rows.npy", rows, {(size_t) p.rows * p.cols, rows.size() / ((size_t) p.rows * p.cols)});
        std::printf("%s: %dx%d cells %dx%d\n", argv[i], img.w, img.h, p.cols, p.rows);
    }
    return 0;
}
