#include <httplib.h>
#include "service/service.h"
#include "media/media.h"
#ifdef DR_GENERATION
#include "service/synthesis.h"
#include <fstream>
#endif

#ifdef _WIN32
#include <bcrypt.h>
#else
#include <openssl/rand.h>
#endif
#include <algorithm>
#include <charconv>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <mutex>
#include <thread>
#include <set>
#include <array>

namespace dr::service {
namespace {
using namespace std::chrono_literals;
using httplib::Request;
using httplib::Response;
using httplib::ContentReader;
using HandlerResult = httplib::Server::HandlerResponse;
constexpr size_t chat_limit = 4 * 1024 * 1024;
constexpr size_t fields_limit = 64 * 1024;
constexpr size_t multipart_limit = media::max_bytes + fields_limit;
constexpr size_t max_results = 128;

Json problem(const std::string& code, const std::string& message) {
    return {{"error", {{"code", code}, {"message", message}}}};
}

void reply(Response& res, int status, const Json& body) {
    res.status = status;
    res.set_content(body.dump(-1, ' ', false, Json::error_handler_t::replace), "application/json");
}

std::string job_id() {
    unsigned char bytes[16];
#ifdef _WIN32
    if (BCryptGenRandom(nullptr, bytes, sizeof bytes, BCRYPT_USE_SYSTEM_PREFERRED_RNG) < 0)
#else
    if (RAND_bytes(bytes, sizeof bytes) != 1)
#endif
        throw Error(500, "id_generation", "unable to create job ID");
    std::string id;
    for (auto b : bytes) {
        constexpr char hex[] = "0123456789abcdef";
        id.push_back(hex[b >> 4]);
        id.push_back(hex[b & 15]);
    }
    return id;
}

struct Job {
    Input input;
    Input::Kind kind{};
    std::shared_ptr<Output> output;
    Progress progress;
    std::string id;
    std::string state = "queued";
    std::deque<std::string> deltas;
    std::string stream_model;
    size_t stream_bytes=0,stream_seq=0;
#ifdef DR_GENERATION
    Clock::time_point started{};
    std::string profile;
#endif
    int status = 0; // Nonzero after publishing a terminal state.
    Json response;
    Clock::time_point expires = Clock::time_point::max();
};
using Ticket = std::shared_ptr<Job>;

#ifdef DR_GENERATION
struct Storage {
    std::filesystem::path dir;
    std::shared_ptr<void> lease;
    void open(int port) {
        namespace fs=std::filesystem;
        dir=fs::temp_directory_path()/("DumbRunner-generations-"+std::to_string(port));
        fs::create_directory(dir);
        auto attrs=GetFileAttributesW(dir.c_str());
        if(attrs==INVALID_FILE_ATTRIBUTES || (attrs&FILE_ATTRIBUTE_REPARSE_POINT))
            throw std::runtime_error("invalid generation spool");
        HANDLE lock=CreateFileW((dir/"owner.lock").c_str(),GENERIC_WRITE,0,nullptr,OPEN_ALWAYS,
                                FILE_FLAG_DELETE_ON_CLOSE,nullptr);
        if(lock==INVALID_HANDLE_VALUE) throw std::runtime_error("generation spool in use");
        lease.reset(lock,[](HANDLE h){CloseHandle(h);});
        // Reclaim only this server's orphaned files, never user CLI output.
        for(auto& file:fs::directory_iterator(dir)) {
            auto name=file.path().filename().wstring();
            if(name.size()==43 && name.starts_with(L"dr-") && name.ends_with(L".partial") &&
               name.substr(3,32).find_first_not_of(L"0123456789abcdef")==name.npos && file.is_regular_file()) {
                std::error_code ec;
                fs::remove(file.path(),ec);
            }
        }
    }
};
void download(Response& res,const std::shared_ptr<Output>& out) {
    struct Stream {
        std::shared_ptr<Output> owner;
        std::ifstream file;
        explicit Stream(std::shared_ptr<Output> result):owner(std::move(result)),file(owner->path,std::ios::binary){}
    };
    auto stream=std::make_shared<Stream>(out);
    if(!stream->file) throw Error(500,"result_missing","generation result unavailable");
    res.status=200;
    res.set_content_provider(std::filesystem::file_size(out->path),out->type,
        [stream](size_t offset,size_t length,httplib::DataSink& sink) {
            char buf[64*1024];
            auto n=std::min(sizeof buf,length);
            return bool(stream->file.seekg(offset).read(buf,n)) && sink.write(buf,n);
        });
}
#endif

// Only this worker touches the model sessions. HTTP threads own request
// parsing and never hold the queue mutex during inference or network writes.
class Queue {
    Engine& engine;
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<Ticket> pending;
    std::map<std::string, Ticket> jobs;
#ifdef DR_GENERATION
    Storage storage;
    // Observed costs are advisory. Never include manuscript or prompt text
    // in the key. An unknown profile still has a hard deadline.
    std::map<std::string, Clock::duration> costs;
    Clock::duration estimate(const Ticket& j) const {
        auto found=costs.find(j->profile);
        return found==costs.end()?Clock::duration::zero():found->second;
    }
#endif
    Ticket running;
    bool stopping = false;
    size_t receiving = 0, receiving_async = 0;
    std::thread worker, timer;

    void finish(Job& j, int status, Json body) {
#ifdef DR_GENERATION
        if(j.output) j.output->finish(status==200);
#endif
        j.input = {};
        if (status!=200) j.output.reset();
        j.status = status;
        j.state = status == 200 ? "succeeded" : status == 409 ? "cancelled" : "failed";
        j.response = std::move(body);
        j.expires = Clock::now() + std::chrono::seconds(engine.config.ttl);
        changed.notify_all();
    }

    void sweep() {
        const auto now = Clock::now();
        std::erase_if(jobs, [&](const auto& pair){ return pair.second->expires <= now; });
        std::erase_if(pending,[&](const Ticket& j) {
            if(j->progress.deadline>now) return false;
            finish(*j,504,problem("deadline_exceeded","request timed out in queue"));
            return true;
        });
    }

    // Inference may occupy the worker for an hour. Expiry and queue deadlines
    // still release storage and input buffers even if nobody polls the server.
    void expire() {
        std::unique_lock lock(mutex);
        while (!stopping) {
            sweep();
            auto next = Clock::time_point::max();
#ifdef DR_GENERATION
            next=expire_generators(engine.config);
#endif
            for (const auto& item : jobs) next = std::min(next, item.second->expires);
            for (const auto& j : pending) next = std::min(next, j->progress.deadline);
            if (next == Clock::time_point::max()) changed.wait(lock);
            else changed.wait_until(lock, next);
        }
    }

    void run() {
        std::unique_lock lock(mutex);
        while (!stopping) {
            sweep();
            if (pending.empty()) {
                changed.wait(lock, [&]{ return stopping || !pending.empty(); });
                continue;
            }
            running = pending.front();
            pending.pop_front();
            auto& j = *running;
            j.state = "running";
#ifdef DR_GENERATION
            j.started = Clock::now();
#endif
            j.progress.http = true;
            j.progress.stage = "starting";
            lock.unlock();
            int status = 200;
            Json result;
            try {
                if(j.kind==Input::Pipeline) {
                    std::filesystem::path directory;
#ifdef DR_GENERATION
                    directory=storage.dir;
#endif
                    result=run_pipeline(engine,j.input,j.progress,directory,j.output);
                } else result = engine.execute(j.input, j.progress, j.output.get());
                j.progress.check();
            } catch (const Error& e) {
                status = e.status;
                result = problem(e.code, e.what());
            } catch (const std::bad_alloc&) {
                status = 503;
                result = problem("out_of_memory", "insufficient inference memory");
            } catch (...) {
                status = 500;
                result = problem("inference_failed", "local inference failed");
            }
            lock.lock();
#ifdef DR_GENERATION
            if(status==200 && !j.profile.empty() && !j.progress.cancel)
                costs[j.profile]=Clock::now()-j.started;
#endif
            if (j.progress.cancel) finish(j, 409, problem("cancelled", "request cancelled"));
            else if (Clock::now() >= j.progress.deadline)
                finish(j, 504, problem("deadline_exceeded", "request timed out"));
            else finish(j, status, std::move(result));
            running.reset();
        }
    }

    void cancel(const Ticket& j) {
        j->progress.cancel = true;
        if (j->state == "queued") {
            std::erase(pending, j);
            finish(*j, 409, problem("cancelled", "request cancelled"));
        }
    }

    void stop() {
        {
            std::lock_guard lock(mutex);
            stopping = true;
            if (running) running->progress.cancel = true;
            changed.notify_all();
        }
        if (worker.joinable()) worker.join();
        if (timer.joinable()) timer.join();
    }

public:
    explicit Queue(Engine& e,[[maybe_unused]] int port) : engine(e) {
#ifdef DR_GENERATION
        if(!engine.config.generators.empty()) storage.open(port);
#endif
        worker = std::thread([this]{ run(); });
        try { timer = std::thread([this]{ expire(); }); }
        catch (...) { stop(); throw; }
    }
    ~Queue() { stop(); }

    template<class Parse>
    Ticket submit(bool async, Parse parse, bool stream=false) {
        auto j = std::make_shared<Job>();
        // Reserve before reading up to 100 MiB or creating a temporary file.
        // Concurrent HTTP readers count against the same limits. Neither I/O
        // nor parsing is performed with the queue mutex held.
        std::unique_lock lock(mutex);
        sweep();
        if (pending.size() + receiving >= static_cast<size_t>(engine.config.max_waiting))
            throw Error(429, "queue_full", "inference queue is full");
        if (async && jobs.size() + receiving_async >= max_results)
            throw Error(429, "results_full", "delete completed jobs or wait for expiry");
        ++receiving;
        if (async) ++receiving_async;
        lock.unlock();
        auto release = [&] {
            lock.lock();
            --receiving;
            if (async) --receiving_async;
        };
        try {
            j->input = parse();
            j->kind = j->input.kind;
            if(stream) {
                j->id=job_id();
                j->stream_model=string_field(j->input.fields,"model");
                if(j->stream_model.empty() || j->stream_model.size()>256 ||
                    j->input.fields.contains("response_format") || j->input.fields.contains("tools"))
                    throw Error(400,"invalid_request","stream accepts plain chat only");
                // run() holds a strong reference for the lifetime of emit.
                j->progress.emit=[this,job=j.get()](const std::string& text) {
                    std::lock_guard guard(mutex);
                    job->progress.check();
                    job->stream_bytes+=text.size();
                    if(job->stream_bytes>4*1024*1024 || job->deltas.size()>=1024)
                        throw Error(413,"stream_limit","stream output buffer exhausted");
                    job->deltas.push_back(text);
                    changed.notify_all();
                };
            }
            j->progress.queued = Clock::now();
            auto timeout = std::chrono::milliseconds(engine.config.timeout*1000LL);
            if(j->kind==Input::Pipeline) {
                validate_pipeline(j->input);
                timeout=std::chrono::milliseconds(number(j->input.fields,"timeout_ms",engine.config.timeout*1000,1,86400000));
            }
#ifdef DR_GENERATION
            if (j->input.generates()) {
                auto& fields=j->input.fields;
                int remaining=number(fields,"timeout_ms",86400000,1,86400000);
                fields.erase("timeout_ms");
                auto admission = admit(engine.config, j->input);
                timeout=std::chrono::milliseconds(std::min(remaining,admission.seconds*1000));
                j->profile=string_field(fields,"model")+"/"+string_field(fields,"size")+"/"+
                    std::to_string(number(fields,"duration_ms",0,0,4000))+"/"+
                    std::to_string(string_field(fields,"input").size()/128);
                j->output = std::make_shared<Output>(storage.dir, admission.bytes);
            }
#endif
            j->progress.deadline = j->progress.queued + timeout;
            if (async) j->id = job_id();
        } catch (...) {
            release();
            throw;
        }
        release();
        j->progress.check();
#ifdef DR_GENERATION
        if(!j->profile.empty()) {
            const auto now=Clock::now();
            auto end=now+estimate(j);
            if(running) end+=std::max(Clock::duration::zero(),running->started+estimate(running)-now);
            for(auto& other:pending) end+=estimate(other);
            if(end>=j->progress.deadline)
                throw Error(503,"deadline_unlikely","estimated generation time exceeds remaining deadline");
        }
#endif
        pending.push_back(j);
        try {
            if (async && !jobs.emplace(j->id, j).second)
                throw Error(500, "id_generation", "job ID collision");
        } catch (...) {
            pending.pop_back();
            throw;
        }
        changed.notify_all();
        return j;
    }

    void wait(const Ticket& j, const Request& req, Response& res) {
        std::unique_lock lock(mutex);
        while (!j->status) {
            if (changed.wait_for(lock, 100ms, [&]{ return j->status != 0; })) break;
            if (Clock::now() >= j->progress.deadline || req.is_connection_closed()) {
                cancel(j);
                throw Error(504, "deadline_exceeded", "request timed out or disconnected");
            }
        }
        lock.unlock();
#ifdef DR_GENERATION
        if(j->status==200 && j->output) {
            if(j->kind==Input::Speech) return download(res,j->output);
            std::ifstream file(j->output->path,std::ios::binary);
            std::string bytes{std::istreambuf_iterator<char>(file),{}};
            if(bytes.size()!=j->response.at("bytes")) throw Error(500,"read_failed","PNG unavailable");
            reply(res,200,{{"data",Json::array({{{"b64_json",httplib::detail::base64_encode(bytes)}}})},
                           {"dr_metrics",j->response}});
            return;
        }
#endif
        reply(res, j->status, j->response);
    }

    void stream(const Ticket& j,Response& res) {
        res.status=200;
        res.set_chunked_content_provider("application/x-ndjson",
            [this,j](size_t,httplib::DataSink& sink) {
                std::unique_lock lock(mutex);
                while(!j->status && j->deltas.empty()) {
                    changed.wait_for(lock,100ms);
                    if(stopping || !sink.is_writable() || Clock::now()>=j->progress.deadline) {
                        cancel(j);
                        return false;
                    }
                }
                Json frame={{"id",j->id},{"seq",j->stream_seq++},{"model",j->stream_model}};
                const bool last=j->deltas.empty();
                if(!last) {
                    frame["delta"]=std::move(j->deltas.front());
                    j->deltas.pop_front();
                } else if(j->status==200) {
                    frame["finish_reason"]=j->response.at("choices")[0].at("finish_reason");
                    frame["usage"]=j->response.at("usage");
                    frame["dr_metrics"]=j->response.at("dr_metrics");
                } else frame["error"]=j->response.at("error");
                lock.unlock();
                auto bytes=frame.dump(-1,' ',false,Json::error_handler_t::replace)+"\n";
                if(!sink.write(bytes.data(),bytes.size())) return false;
                if(last) sink.done();
                return true;
            },[this,j](bool success) {
                if(success) return;
                std::lock_guard guard(mutex);
                if(!j->status) cancel(j);
            });
    }

    enum class Route { Analysis, Pipeline, Generation, Video };
    void inspect(const std::string& id, bool remove, Response& res,
                 Route route=Route::Analysis,[[maybe_unused]] bool content=false) {
        std::unique_lock lock(mutex);
        sweep();
        const auto it = jobs.find(id);
        const bool pipeline=route==Route::Pipeline;
        const bool generated=route==Route::Generation || route==Route::Video;
        if (it == jobs.end() || pipeline!=(it->second->kind==Input::Pipeline) ||
            generated!=(it->second->kind>=Input::Speech) ||
            (route==Route::Video && it->second->kind!=Input::Video))
            throw Error(404, "not_found", "unknown or expired job");
        auto j = it->second;
#ifdef DR_GENERATION
        if(content) {
            if(j->status!=200) throw Error(409,"not_ready","generation has no completed content");
            lock.unlock();
            if(!j->output) throw Error(404,"no_content","text result is in the job response");
            return download(res,j->output);
        }
#endif
        if (remove && j->status) {
            jobs.erase(it);
            lock.unlock();
            reply(res, 200, {{"id", id}, {"deleted", true}});
            return;
        }
        if (remove) cancel(j);
        const auto progress=j->progress.snapshot();
        Json body = {{"id", id}, {"status", j->state}, {"stage", progress.stage},
                     {"completed", progress.completed}};
        if(generated || pipeline) body["total"]=progress.total;
        if(pipeline) body["step"]=j->progress.step.load();
        if (j->status == 200) body["result"] = j->response;
        else if (j->status) {
            body["error"] = j->response.at("error");
            body["error"]["status"] = j->status;
            if(generated) {
                body["error"]["stage"]=body["stage"];
                body["error"]["retryable"]=j->status==503 || j->status==504 || j->status==507;
            }
        }
        if (remove) body["cancel_requested"] = true;
        lock.unlock();
        reply(res, remove ? 202 : 200, body);
    }
};

[[noreturn]] void bad(const char* reason) { throw Error(400, "invalid_request", reason); }
[[noreturn]] void too_large() { throw Error(413, "payload_too_large", "request size limit exceeded"); }

size_t length(const Request& req, size_t limit) {
    if (req.has_header("Content-Encoding"))
        throw Error(415, "unsupported_media", "send an uncompressed request body");
    if (req.get_header_value_count("Content-Length") != 1 || req.has_header("Transfer-Encoding"))
        throw Error(411, "length_required", "provide Content-Length");
    const auto s = req.get_header_value("Content-Length");
    size_t n = 0;
    auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (ec != std::errc{} || end != s.data() + s.size()) bad("invalid Content-Length");
    if (n > limit) too_large();
    return n;
}

Json parse_object(const std::string& body) {
    std::array<std::set<std::string>,18> keys;
    auto fields = Json::parse(body, [&](int depth, Json::parse_event_t event, Json& value) {
        if (depth > 16) bad("excessive JSON nesting");
        if(event==Json::parse_event_t::object_start) keys[depth+1].clear();
        if(event==Json::parse_event_t::key && !keys[depth].insert(value.get<std::string>()).second)
            bad("duplicate JSON field");
        return true;
    }, false);
    if (!fields.is_object()) bad("expected JSON object");
    return fields;
}

Input chat_input(const Request& req, const ContentReader& reader) {
    const auto size = length(req, chat_limit);
    auto type = req.get_header_value("Content-Type");
    if (type.substr(0, type.find(';')) != "application/json")
        throw Error(415, "unsupported_media", "expected application/json");
    std::string body;
    body.reserve(size);
    if (!reader([&](const char* data, size_t n) {
        if (n > size - body.size()) too_large();
        body.append(data, n);
        return true;
    })) bad("incomplete JSON body");
    auto fields=parse_object(body);
    return {Input::Chat, std::move(fields), {}};
}

#ifdef DR_MEDIA
Input upload(const Request& req, const ContentReader& reader, Input::Kind kind) {
    const auto size = length(req, multipart_limit);
    if (!req.is_multipart_form_data())
        throw Error(415, "unsupported_media", "expected multipart/form-data");
    Input input{kind};
    const auto file_part=kind==Input::Video?"input_reference":"file";
    std::string part;
    size_t text_size = 0;
    bool file = false;
    // Stream directly to owned bytes. The client-provided filename never
    // becomes a path, URL, shell argument, or temporary file.
    const bool read = reader([&](const httplib::FormData& header) {
        part = header.name;
        if (part == file_part) {
            if (file || header.filename.empty()) bad("expected one uploaded file");
            file = true;
            input.file.reserve(std::min(size, media::max_bytes));
        } else {
            if (!header.filename.empty() || part.empty() || part.size() > 32 ||
                input.fields.size() >= 8 || input.fields.contains(part)) bad("invalid or duplicate field");
            input.fields[part] = "";
        }
        return true;
    }, [&](const char* data, size_t n) {
        if (part == file_part) {
            if (n > media::max_bytes - input.file.size()) too_large();
            input.file.insert(input.file.end(), data, data + n);
        } else {
            if (n > fields_limit - text_size) too_large();
            text_size += n;
            input.fields.at(part).get_ref<std::string&>().append(data, n);
        }
        return true;
    });
    if (!read || input.file.empty()) bad("invalid multipart or empty file");
    if(kind==Input::Pipeline) {
        only_keys(input.fields,{"pipeline"});
        input.fields=parse_object(string_field(input.fields,"pipeline"));
    } else if (kind == Input::Transcribe) only_keys(input.fields, {"model","language","response_format"});
    else if(kind==Input::Video) {
        for(auto key:{"seed","duration_ms","timeout_ms"}) {
            if(!input.fields.contains(key)) continue;
            auto s=string_field(input.fields,key);
            int n=0;
            auto [p,ec]=std::from_chars(s.data(),s.data()+s.size(),n);
            if(ec!=std::errc() || p!=s.data()+s.size()) bad("invalid video numeric field");
            input.fields[key]=n;
        }
    } else {
        only_keys(input.fields, {"task","prompt","language"});
        const auto prompt = string_field(input.fields, "prompt");
        const auto task = string_field(input.fields, "task", prompt.empty() ? "summary" : "qa");
        if ((task != "summary" && task != "qa" && task != "voice_chat") ||
            (task == "qa") != !prompt.empty() || prompt.size() > 16384)
            throw Error(400, "invalid_task", "expected summary, qa with prompt or voice_chat");
    }
    try { (void)input.fields.dump(); } catch (const Json::exception&) { bad("expected UTF-8 text fields"); }
    try { media::validate_header(input.file); }
    catch (const media::Unsupported&) { throw Error(415, "unsupported_media", "unsupported or damaged media"); }
    return input;
}
#endif
} // namespace

void serve(Engine& engine, const std::string& address, int port) {
    const auto host = address == "localhost" ? "127.0.0.1" : address;
    if ((host != "127.0.0.1" && host != "::1") || port < 1 || port > 65535)
        throw std::invalid_argument("expected a loopback address and port 1-65535");
    Queue queue(engine,port);
    httplib::Server server;
    const auto threads = static_cast<size_t>(engine.config.max_waiting) + 4;
    server.new_task_queue = [threads]{ return new httplib::ThreadPool(threads, threads, 32); };
    server.set_read_timeout(15);
    server.set_write_timeout(15);
    server.set_keep_alive_max_count(1);
    server.set_payload_max_length(multipart_limit);
    server.set_default_headers({{"Cache-Control","no-store"},{"X-Content-Type-Options","nosniff"}});
    server.set_pre_routing_handler([&](const Request& req, Response& res) {
        const auto authority = req.get_header_value("Host");
        const auto suffix = ":" + std::to_string(port);
        const auto local = [&](std::string name) {
            return authority == name + suffix || (port == 80 && authority == name);
        };
        if (!(local("127.0.0.1") || local("[::1]") || local("localhost")) ||
            (req.has_header("Origin") && req.get_header_value("Origin") != "http://" + authority)) {
            reply(res, 403, problem("forbidden", "loopback clients only"));
            return HandlerResult::Handled;
        }
        if (!req.params.empty() || (req.method != "POST" && (req.has_header("Transfer-Encoding") ||
            req.get_header_value("Content-Length", "0") != "0"))) {
            reply(res, 400, problem("invalid_request", "unexpected query or body"));
            return HandlerResult::Handled;
        }
        return HandlerResult::Unhandled;
    });
    server.set_exception_handler([](const Request&, Response& res, std::exception_ptr ex) {
        try { std::rethrow_exception(ex); }
        catch (const Error& e) { reply(res, e.status, problem(e.code, e.what())); }
        catch (...) { reply(res, 500, problem("internal_error", "request failed")); }
    });
    server.set_error_handler([](const Request&, Response& res) {
        if (res.body.empty()) reply(res, res.status, problem("http_error", "invalid or unavailable HTTP route"));
    });
    server.Get("/health", [](const Request&, Response& res) {
        reply(res, 200, {{"status","ok"},{"ready",true}});
    });
    server.Get("/v1/models", [&](const Request&, Response& res) { reply(res, 200, engine.models()); });
    server.Get("/dr/v1/capabilities", [&](const Request&,Response& res){reply(res,200,engine.capabilities());});
    server.Post("/dr/v1/pipelines",[&](const Request& req,Response& res,const ContentReader& reader) {
        auto j=queue.submit(true,[&] {
#ifdef DR_MEDIA
            if(req.is_multipart_form_data()) return upload(req,reader,Input::Pipeline);
#endif
            auto input=chat_input(req,reader);
            input.kind=Input::Pipeline;
            return input;
        });
        reply(res,202,{{"id",j->id},{"status","queued"}});
    });
    const std::string pipelines="/dr/v1/pipelines/([0-9a-f]{32})";
    server.Get(pipelines,[&](const Request& req,Response& res){queue.inspect(req.matches[1],false,res,Queue::Route::Pipeline);});
    server.Delete(pipelines,[&](const Request& req,Response& res){queue.inspect(req.matches[1],true,res,Queue::Route::Pipeline);});
#ifdef DR_GENERATION
    server.Get(pipelines+"/content",[&](const Request& req,Response& res){queue.inspect(req.matches[1],false,res,Queue::Route::Pipeline,true);});
#endif
    server.Post("/dr/v1/chat/stream", [&](const Request& req, Response& res, const ContentReader& reader){
        queue.stream(queue.submit(false,[&]{return chat_input(req,reader);},true),res);
    });
#ifdef DR_GENERATION
    auto generate=[&](const Request& req,Response& res,const ContentReader& reader) {
        bool worker=req.path=="/dr/v1/generations";
        bool movie=req.path=="/v1/videos" || (worker && req.is_multipart_form_data());
        bool async=worker || movie;
        auto j=queue.submit(async,[&] {
            auto input=movie?upload(req,reader,Input::Video):chat_input(req,reader);
            if(worker) {
                auto kind=string_field(input.fields,"kind");
                input.fields.erase("kind");
                if(movie && kind!="video") bad("expected kind=video");
                if(!movie) {
                    if(kind=="speech") input.kind=Input::Speech;
                    else if(kind=="image") input.kind=Input::Image;
                    else bad("expected speech or image JSON, or multipart video");
                }
            } else if(movie) {
                if(input.fields.contains("output_format")) bad("use the Worker endpoint for raw frames");
            } else input.kind=req.path=="/v1/audio/speech"?Input::Speech:Input::Image;
            return input;
        });
        if(async) reply(res,202,{{"id",j->id},{"status","queued"}});
        else queue.wait(j,req,res);
    };
    for(auto path:{"/v1/audio/speech","/v1/images/generations","/v1/videos","/dr/v1/generations"})
        server.Post(path,generate);
    for(bool video:{false,true}) {
        std::string route=video?"/v1/videos/":"/dr/v1/generations/";
        route+="([0-9a-f]{32})";
        server.Get(route,[&,video](const Request& req,Response& res){queue.inspect(req.matches[1],false,res,video?Queue::Route::Video:Queue::Route::Generation);});
        server.Delete(route,[&,video](const Request& req,Response& res){queue.inspect(req.matches[1],true,res,video?Queue::Route::Video:Queue::Route::Generation);});
        server.Get(route+"/content",[&,video](const Request& req,Response& res){queue.inspect(req.matches[1],false,res,video?Queue::Route::Video:Queue::Route::Generation,true);});
    }
#endif
    server.Post("/v1/chat/completions", [&](const Request& req, Response& res, const ContentReader& reader) {
        queue.wait(queue.submit(false, [&]{ return chat_input(req, reader); }), req, res);
    });
#ifdef DR_MEDIA
    server.Post("/v1/audio/transcriptions", [&](const Request& req, Response& res, const ContentReader& reader) {
        queue.wait(queue.submit(false, [&]{ return upload(req, reader, Input::Transcribe); }), req, res);
    });
    server.Post("/dr/v1/analyses", [&](const Request& req, Response& res, const ContentReader& reader) {
        auto j = queue.submit(true, [&]{ return upload(req, reader, Input::Analyze); });
        reply(res, 202, {{"id",j->id},{"status","queued"}});
    });
    const auto route = R"(/dr/v1/analyses/([0-9a-f]{32}))";
    server.Get(route, [&](const Request& req, Response& res) { queue.inspect(req.matches[1], false, res); });
    server.Delete(route, [&](const Request& req, Response& res) { queue.inspect(req.matches[1], true, res); });
#endif
    if (!server.bind_to_port(host, port)) throw std::runtime_error("cannot bind local HTTP port");
    std::cout << "DumbRunner listening on " << host << ":" << port << std::endl;
    if (!server.listen_after_bind()) throw std::runtime_error("local HTTP server stopped unexpectedly");
}
} // namespace dr::service
