// inkling --serve: the engine behind a front-end, JSON lines on stdin / stdout (serve.cpp)
#pragma once
#include "model.h"
#include <string>

namespace ink {
struct ServeOptions {
    int ctx = 4096;
    std::string draft;   // mtp.safetensors, or empty: no speculative decoding
    int width = 4;       // tokens a verify pass takes
    int rewind = 7680;   // positions past the window the windowed rings keep, so a conversation can go back that far
};
int run_serve(const Model & m, const ServeOptions & o);
} // namespace ink
