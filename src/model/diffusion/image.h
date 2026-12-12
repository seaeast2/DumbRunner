#pragma once
#include "service/service.h"

namespace dr::gen {
// Packed RGB24. The caller verifies the manifest and configures tensor::Device.
std::vector<uint8_t> image(const std::filesystem::path& root, const service::Json& fields,
                           int width, int height, service::Progress& progress, service::Json& metadata);
}
