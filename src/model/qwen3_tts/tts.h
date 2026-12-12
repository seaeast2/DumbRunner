#pragma once
#include "service/service.h"

namespace dr::gen {
// CustomVoice accepts Korean text and registered speakers only.
std::vector<std::string> phrases(const std::string& text);
std::string speech_instruction(const service::Json& fields);
std::vector<float> speak(const std::filesystem::path& root,const service::Json& fields,
                         service::Progress& progress,service::Json& metadata);
}
