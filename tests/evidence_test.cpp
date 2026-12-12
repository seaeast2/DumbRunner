#include "service/evidence.h"
#include <iostream>

using namespace dr::service;
using namespace dr::service::evidence;

namespace {
void require(bool ok) {
    if(!ok) throw std::runtime_error("evidence check failed");
}
// Fixed token counts force the real context planner through multiple chunks
// without requiring model weights or modifying the executable's context.
struct Fixture {
    struct { size_t ctx=720; } settings;
    struct {
        std::string encode(const std::string&,bool) { return std::string(100,'x'); }
    } tokenizer;
    size_t length(const std::string&,const std::string&) const { return 50; }
    std::string reply;
    std::string final_prompt;
    int chunks=0;
    std::string ask(const std::string& input,const Check& check,int count,const std::string&,VisualInput,Json*) {
        check();
        if(count==160) {
            int i=chunks++*4;
            return Json{{"answer","do not replace the original with this text"},
                        {"evidence_ids",Json::array({"s"+std::to_string(i+2),"s"+std::to_string(i+4)})}}.dump();
        }
        require(count==256);
        final_prompt=input;
        return reply;
    }
};
}
int main() {
    ObjectPrefix prefix{R"({"lines":[)"};
    require(!prefix.accept("}"));
    require(prefix.accept(R"({"id":"a","instruction":")"));
    const std::string word="지금";
    for(char byte:word) require(prefix.accept(std::string(1,byte)));
    require(!prefix.accept("\n") && !prefix.complete);
    require(prefix.accept(R"(","review":tru)"));
    require(!prefix.accept("x"));
    require(prefix.accept("e}") && !prefix.complete);
    require(!prefix.accept("]} extra") && prefix.accept("]}") && prefix.complete);
    require(!prefix.accept(" ") && output_object(prefix.bytes)["lines"][0]["instruction"]==word);
    require(!looping("한 번 더 말해 주세요. 한 번 더 말해 주세요."));
    require(looping("내용이 반복 → 반복 → 반복 → 반복 → 반복 → 반복 → 반복 →"));
    Json timeline=Json::object();
    require(brief_timeline({{"f1",0,"scene"},{"s1",500,"speech"},{"f2",1000,"scene"},
                            {"s2",1250,"speech"},{"f3",1500,"change"}},timeline));
    require(timeline["evidence_ids"]==Json::array({"f1","s1","s2","f3"}));
    std::vector<Source> sources;
    for(int i=1;i<=12;++i) sources.push_back({"s"+std::to_string(i),i*1000,"ORIGINAL-"+std::to_string(i)+"!"});
    require(!brief_timeline(sources,timeline));
    const auto run=[&](std::string reply,bool valid) {
        Fixture f;
        f.reply=reply;
        Json result={{"evidence_ids",Json::array()},{"warnings",Json::array()}};
        synthesize(f,"where",sources,[]{},result);
        require(f.chunks==3 && result["metrics"]["source_chunks"]==3);
        auto& text=f.final_prompt;
        require(text.find("ORIGINAL-2!")<text.find("ORIGINAL-6!") && text.find("ORIGINAL-6!")<text.find("ORIGINAL-10!"));
        require(text.find("ORIGINAL-10!")!=text.npos && text.find("ORIGINAL-5!")==text.npos);
        require(text.find("do not replace")==text.npos);
        if(valid) {
            require(result["answer"]=="ok" && result["evidence_ids"]==Json::array({"s2","s10"}));
        } else {
            require(result["answer"].is_null() && result["evidence_ids"].empty());
            require(result["warnings"][0]["code"]=="insufficient_evidence");
        }
    };
    run(R"({"answer":"ok","evidence_ids":["s2","s2","s10"]})",true);
    run("```json\n{\"answer\":\"ok\",\"evidence_ids\":[\"s2\",\"s10\"]}\n```",true);
    run(R"(prose {"answer":"ok","evidence_ids":["s2"]})",false);
    run(R"({"answer":"foo","evidence_ids":["s2","s999"]})",false);
    run(R"({"answer":"foo","evidence_ids":["s5"]})",false);
    run(R"({"answer":"foo","evidence_ids":[3]})",false);
    run(R"({"answer":"foo","evidence_ids":[]})",false);
    run(R"({"answer":"  ","evidence_ids":["s2"]})",false);
    run(R"({"answer":"foo","evidence_ids":[)",false);
    std::cout<<"context split, original citations, invalid IDs and truncated answers passed\n";
}
