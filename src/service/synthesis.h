#pragma once
#include "service.h"
#include <set>
#include <mutex>

namespace dr::service {
struct Verification;
struct Generator {
    std::string id,role,backend,revision,reason,manifest_sha256;
    std::filesystem::path root,manifest_path;
    int timeout=0;
    Json manifest;
    mutable std::mutex mutex;
    mutable std::shared_ptr<const Verification> cached;
    mutable bool executed=false,unpinned=false;
    mutable Clock::time_point expires=Clock::time_point::max();
    std::shared_ptr<const Verification> verify(const Check& poll,Json& metrics) const;
    void release() const;
    void complete() const;
    Clock::time_point expire() const;
    bool installed() const;
    Json describe() const;
private:
    void invalidate_locked() const;
};
void clear_generation_context();
Clock::time_point expire_generators(const Config& cfg);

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
    // HTTP jobs keep their verification alive until the queue decides the final status.
    std::shared_ptr<const Generator> pending_model;
    std::shared_ptr<const Verification> pending_verification;
    void finish(bool success);
};
struct FrameCount { int inference, output; };
FrameCount frame_count(int duration_ms);
struct Admission { int seconds; uint64_t bytes; };
Admission admit(const Config& config,Input& request,bool pending_image=false);
void register_generators(Config& config,const Json& generators,const std::filesystem::path& source,
                         std::set<std::string>& ids);
Json synthesize(const Config& config,const Input& request,Progress& progress,Output& output);
}
