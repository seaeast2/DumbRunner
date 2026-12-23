#include "service/service.h"
#include "service/direction.h"
#include "service/decision.h"
#include <fstream>
#include <iostream>
#ifdef _WIN32
#include <process.h>
constexpr auto process_id = _getpid;
#else
#include <unistd.h>
constexpr auto process_id = getpid;
#include <fcntl.h>
#include <sys/file.h>
#endif

namespace fs = std::filesystem;
using namespace dr::service;
namespace {
constexpr auto abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
constexpr auto def = "cb8379ac2098aa165029e3938a51da0bcecfc008fd6795f401178647f96c5b34";

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
template<class F> void rejects(const char* code, F fn) {
    try { fn(); }
    catch (const Error& e) {
        if (e.code == code) return;
        throw;
    }
    throw std::runtime_error(std::string("expected ") + code);
}

// Digest verification runs before model parsing, so small known byte strings suffice.
struct Files {
    fs::path root = fs::temp_directory_path() / ("dr-digest-" + std::to_string(process_id()));
    std::vector<fs::path> created;
    Files() { require(fs::create_directory(root), "cannot create test directory"); }
    fs::path write(const std::string& name, const std::string& bytes) {
        fs::path path = root / name;
        std::ofstream out(path, std::ios::binary);
        out << bytes;
        require(bool(out), "write test file");
        created.push_back(path);
        return path;
    }
    ~Files() {
        std::error_code ignored;
        for (const auto& f : created) fs::remove(f, ignored);
        fs::remove(root, ignored);
    }
};

void directions() {
    const auto request=Json::parse(R"({
        "characters":[{"id":"person"}],"sceneContext":[],
        "before":[{"id":"before"}],"after":[{"id":"after"}],
        "lines":[{"id":"one","blockId":"p1","sourceCharacterId":"person"},
                 {"id":"two","blockId":"p2","sourceCharacterId":"deleted"}]})");
    DirectionPrefix parser(R"({"lines":[)",request);
    require(!parser.accept("]}"),"missing direction entries");
    require(!parser.accept(R"({"id":"before")"),"wrong ID");
    require(!parser.accept(R"({"id":"one","direction":{"characterId":null)"),"changed speaker");
    require(parser.accept(R"({"id":"one","direction":{"characterId":"person","listener":")"),"first row");
    require(parser.accept(R"(동생","intent":"멈춰","emotion":"걱정","intensity":)"),"cross-field token");
    require(!parser.accept("6"),"invalid direction intensity");
    require(!parser.accept(R"(1,"instruction":"   ")"),"blank direction");
    require(parser.accept(R"(3,"instruction":"조심히 \"천천히\"","evidence":[)"),"quoted string");
    require(!parser.accept(R"("p2")"),"wrong evidence");
    require(parser.accept(R"("p1"],"review":false}})"),"first row end");
    require(!parser.accept("]}"),"premature array close");
    require(!parser.accept(R"(,{"id":"one")"),"duplicate direction entry");
    const std::string rest=R"(,{"id":"two","direction":{"characterId":null,"listener":"누나","intent":"질문","emotion":"기대","intensity":1,"instruction":"짧게","evidence":["p2"],"review":)";
    for(char c:rest) require(parser.accept(std::string_view(&c,1)),"split UTF-8");
    require(!parser.accept("false}}]}"),"unknown speaker needs review");
    require(parser.accept("true}}]}") && parser.complete(),"complete direction");
    require(!parser.accept("x"),"trailing output");
}

void verify_registry() {
    Files files;
    const std::string primary = "test-00001-of-00002.gguf", sibling = "test-00002-of-00002.gguf";
    files.write(primary, "abc");
    const auto second = files.write(sibling, "def");
    Json registry = {{"text", {{"id", "local"}, {"path", primary}, {"sha256", abc},
                               {"shard_sha256", {{sibling, def}}}}}};
    auto config = files.write("config.json", registry.dump());
    Entry model = Config(config).get("text");
    require(model.thinking_tokens==256,"default thinking budget");
    for(int limit : {0,64,4096,4097,-1}) {
        auto custom=registry;
        custom["text"]["thinking_tokens"]=limit;
        auto path=files.write("thinking.json", custom.dump());
        if(limit<0 || limit>4096) rejects("invalid_request", [&]{Config invalid(path);});
        else require(Config(path).get("text").thinking_tokens==limit,"custom thinking budget");
    }
    {
        const auto verified = verify_file(model);
        require(verified.size() == 2, "GGUF shard count");
#ifdef _WIN32
        std::ofstream blocked(second, std::ios::app | std::ios::binary);
        require(!blocked, "verified shard remained writable during model load");
#else
        int fd = open(second.c_str(), O_RDWR);
        require(fd >= 0, "open competing writer");
        require(flock(fd, LOCK_EX | LOCK_NB) < 0 && errno == EWOULDBLOCK, "missing shared lock");
        close(fd);
#endif
    }
    files.write(sibling, "abc");
    rejects("hash_mismatch", [&] { (void)verify_file(model); });
    model.shard_hashes.clear();
    rejects("shard_manifest_mismatch", [&] { (void)verify_file(model); });
    registry["text"]["shard_sha256"] = {{"../outside.gguf", def}};
    files.write("config.json", registry.dump());
    rejects("invalid_request", [&] { Config invalid(config); });

    model.path = files.write("weights.index.json",
        R"({"weight_map":{"a":"a.safetensors","b":"b.safetensors","c":"a.safetensors"}})");
    model.hash = "b2e06ce288ea7e879e1fd72761c557d610a208a9689f7b92910f0f3bbcdac091";
    model.shard_hashes = {{"a.safetensors", abc}, {"b.safetensors", def}};
    files.write("a.safetensors", "abc");
    rejects("model_unavailable", [&] { (void)verify_file(model); });
    files.write("b.safetensors", "def");
    require(verify_file(model).size() == 3, "index and unique shard count");
    model.shard_hashes["b.safetensors"] = abc;
    rejects("hash_mismatch", [&] { (void)verify_file(model); });
    model.shard_hashes.erase("b.safetensors");
    rejects("shard_manifest_mismatch", [&] { (void)verify_file(model); });
    files.write("weights.index.json", R"({"weight_map":{"a":"../a.safetensors"}})");
    model.hash = "6b8b5c581d690bcc5f91060d32a921e3ef147951d1e3ce4f41efd041d45629d0";
    rejects("invalid_shard_index", [&] { (void)verify_file(model); });

    model.path = files.write("single.gguf", std::string(2 << 20, 'x'));
    model.hash = "6932fd31e5daf4739b9fa78ff777b2831b0995cc1d0b0093cac80601902013bc";
    model.shard_hashes.clear();
    int polls = 0;
    rejects("cancelled", [&] {
        (void)verify_file(model, [&] {
            if (++polls == 2) throw Error(409, "cancelled", "stop after first chunk");
        });
    });
    require(verify_file(model).size() == 1, "single-file verification after cancellation");
}
} // namespace

int main() {
    try {
        verify_registry();
        directions();
        DecisionPrefix plan(false);
        require(!plan.accept(R"({"knowledge":false,"query":"x"})"),"extra fields");
        const std::string sample=R"({"knowledge":true,"answer":"\"서울\"","query":"한국 수도","stable":true,"proposal":false})";
        for(char ch:sample) require(plan.accept(std::string_view(&ch,1)),"split UTF8");
        require(plan.complete && !plan.accept("x"),"one object only");
        DecisionPrefix search(true);
        require(!search.accept(R"({"query":""})") && !search.accept(R"({"query":"a","stop":true})"),"query shape");
        require(!search.accept("{\"query\":\""+std::string(193,'x')),"query bound");
        require(search.accept(R"({"stop":true})") && search.complete,"stop");
        DecisionPrefix query(true);
        require(query.accept(R"({"query":"공개 정보"})") && query.complete,"query");
        std::cout << "service model verification passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
