#pragma once
#include "media.h"
#include <string>

namespace dr::media {
struct Swatch {
    std::string rgb,name;
    int percent;
    bool border;
};
// Report large, nearly uniform areas only. Complex photos may have none.
std::vector<Swatch> palette(const Frame&);
}
