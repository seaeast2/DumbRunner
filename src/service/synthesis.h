#pragma once
#include "service.h"
#include <set>

namespace dr::service {
struct Generator {
    std::string id,role,backend,revision,reason;
    std::filesystem::path root;
    int timeout=0;
    Json manifest;
    mutable std::atomic<bool> verified=false, executed=false;
    bool installed() const;
    Json describe() const;
};

// The temporary file stays private while writing. A download retains a shared
// owner until the last byte has been sent, independently of the queue entry.
struct Output {
    std::filesystem::path path;
    std::string type;
    explicit Output(const std::filesystem::path& dir,uint64_t required);
    Output(const Output&)=delete;
    Output& operator=(const Output&)=delete;
    ~Output();
    void publish(const std::filesystem::path& destination,bool overwrite);
};
struct FrameCount { int inference, output; };
FrameCount frame_count(int duration_ms);
struct Admission { int seconds; uint64_t bytes; };
Admission admit(const Config& config,Input& request,bool pending_image=false);
void register_generators(Config& config,const Json& generators,const std::filesystem::path& source,
                         std::set<std::string>& ids);
Json synthesize(const Config& config,const Input& request,Progress& progress,Output& output);
}
