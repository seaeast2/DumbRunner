#pragma once
#include "service/service.h"
#include <span>

namespace dr::gen {
// The caller owns the output transaction and trims the inference tail.
using EmitFrame = std::function<void(std::span<const uint8_t>)>;
void video(const std::filesystem::path& root,const service::Json& fields,int width,int height,
           int frames,std::span<const uint8_t> rgb,int src_w,int src_h,const EmitFrame& emit,
           service::Progress& progress,service::Json& metadata);
}
