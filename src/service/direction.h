#pragma once
#include "service.h"
#include <set>

namespace dr::service {
// Additional prefix constraints solely for the Worker's line-direction
// request. ObjectPrefix continues to check JSON, escapes and split UTF-8.
// A token may finish one field and start the next, so commit its whole
// transition only after both checks succeed.
class DirectionPrefix {
    using Choices=std::vector<std::string>;
    std::vector<Choices> parts;
    struct Cursor {
        size_t part=0;
        std::string partial;
        bool escaped=false,nonblank=false,unknown=false;
    } cursor;
    ObjectPrefix syntax;
    bool advance(Cursor& state,char c) const {
        if(state.part==parts.size()) return false;
        const auto& choices=parts[state.part];
        if(choices.empty()) {
            // String content, including its closing quote.
            if(!state.escaped && c=='"') {
                if(!state.nonblank) return false;
                state.nonblank=false;
                ++state.part;
            } else {
                if(c!=' ' && c!='\\') state.nonblank=true;
                state.escaped=!state.escaped && c=='\\';
            }
            return true;
        }
        state.partial.push_back(c);
        for(auto& option:choices) {
            if(option=="false" && state.unknown) continue;
            if(!option.starts_with(state.partial)) continue;
            if(option==state.partial) {
                if(option=="null") state.unknown=true;
                if(option=="true" || option=="false") state.unknown=false;
                state.partial.clear();
                ++state.part;
            }
            return true;
        }
        return false;
    }
public:
    explicit DirectionPrefix(const std::string& prefix,const Json& data):syntax{prefix} {
        if(prefix!=R"({"lines":[)" || !data.contains("sceneContext") ||
           !data.contains("characters") || !data["characters"].is_array() ||
           !data.contains("lines") || !data["lines"].is_array() || data["lines"].empty()) return;
        std::set<std::string> known,ids;
        for(auto& person:data["characters"]) {
            if(!person.contains("id") || !person["id"].is_string()) return;
            known.insert(person["id"].dump());
        }
        std::vector<Choices> schema;
        for(auto& line:data["lines"]) {
            if(!line.contains("id") || !line["id"].is_string() ||
               !line.contains("blockId") || !line["blockId"].is_string() ||
               !ids.insert(line["id"].dump()).second) return;
            schema.push_back({std::string(schema.empty()?"":",")+R"({"id":)"+line["id"].dump()+
                              R"(,"direction":{"characterId":)"});
            if(line.contains("sourceCharacterId")) {
                auto speaker=line["sourceCharacterId"].dump();
                schema.push_back({known.contains(speaker)?speaker:"null"});
            } else {
                Choices speakers(known.begin(),known.end());
                speakers.push_back("null");
                schema.push_back(std::move(speakers));
            }
            for(auto name:{"listener","intent","emotion"}) {
                schema.push_back({",\""+std::string(name)+"\":\""});
                schema.emplace_back();
            }
            schema.push_back({R"(,"intensity":)"});
            schema.push_back({"0","1","2","3","4","5"});
            schema.push_back({R"(,"instruction":")"});
            schema.emplace_back();
            schema.push_back({R"(,"evidence":[)"+line["blockId"].dump()+R"(],"review":)"});
            schema.push_back({"true","false"});
            schema.push_back({"}}"});
        }
        schema.push_back({"]}"});
        parts=std::move(schema);
    }
    bool accept(std::string_view piece) {
        auto next=cursor;
        if(!parts.empty()) for(char c:piece) if(!advance(next,c)) return false;
        if(!syntax.accept(piece)) return false;
        cursor=std::move(next);
        return true;
    }
    bool complete() const {return syntax.complete;}
};
}
