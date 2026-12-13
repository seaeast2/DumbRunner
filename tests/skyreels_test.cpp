#include "model/skyreels/pipeline.h"
#include "sky_replay.h"
#include <iostream>
#include <numeric>
using namespace dr::gen::sky;
namespace {
bool close(float a,float b) {return std::abs(a-b)<=1e-5f+1e-4f*std::abs(b);}

void tokenizer() {
    Json vocab=Json::parse(R"({"type":"Unigram","unk_id":3,"byte_fallback":false,"vocab":[
        ["<pad>",0],["</s>",0],["<s>",0],["<unk>",0],["▁",-1],["비",-2],
        ["▁비",-1],["가",-1],["▁비가",-3],["▁출발",-1]]})");
    require(tokenize(vocab,"")==std::vector<int>{1},"blank conditioning");
    require(tokenize(vocab," 비가  \t 출발\n")==std::vector<int>({6,7,9,1}),"Unigram path");
    require(tokenize(vocab,"🙂🙂")==std::vector<int>({4,3,1}),"unknown span");
    require(tokenize(vocab,"&#xBE44;&amp;#44032;")==tokenize(vocab,"비가"),"HTML decoding");
    require(tokenize(vocab,"\u1107\u1175\u1100\u1161")==tokenize(vocab,"비가"),"NFC");
    Json full={{"model",vocab},{"added_tokens",Json::array({{{"content","<s>"},{"id",2}}})}};
    require(tokenize(full,"비 &lt;s&gt; 출발")==std::vector<int>({6,4,2,9,1}),"added T5 token");
    require(bucket(0)==0 && bucket(-7)==7 && bucket(8)==24 &&
            bucket(-128)==15 && bucket(511)==31,"bidirectional relative position");
}

void geometry() {
    Vec tiny={3e-13f,4e-13f,0,0};
    rms(tiny,Vec(4,1.f),0);
    require(close(tiny[0],.6f) && close(tiny[1],.8f),"Wan normalization epsilon");
    auto image=pad(Pixels{255,0,0,0,255,0},2,1,2,3);
    require(image==Pixels({0,0,0,0,0,0,255,0,0,0,255,0,0,0,0,0,0,0}),"aspect pad");
    auto resized=pad(Pixels{17,59,91},1,1,5,5);
    for(size_t i=0;i<resized.size();i+=3) require(resized[i]==17 && resized[i+1]==59 &&
                                                   resized[i+2]==91,"constant resize");
    Shape s{4,4,3};
    Vec x(s.tokens()*64),c(x.size(),99);
    std::iota(x.begin(),x.end(),1.f);
    auto tokens=patch(s,x,c);
    Vec out(x.size());
    for(int i=0;i<s.tokens();++i) for(int j=0;j<4;++j) {
        auto base=tokens.data()+144*i+j;
        require(base[16*4]==(i<4?1.f:0.f) && base[35*4]==99,"first image mask");
        for(int ch=0;ch<16;++ch) out[i*64+j*16+ch]=base[ch*4];
    }
    require(unpatch(s,out)==x,"patch round trip");
    Vec rope(size_t(s.tokens())*1536);
    for(size_t j=0;j<rope.size();j+=2) rope[j]=1;
    rotate(s,rope);
    for(auto pos:{4*1536,2*1536+44,1536+86})
        require(close(rope[pos],std::cos(1.f)) && close(rope[pos+1],std::sin(1.f)),"rope axis");
    require(rope[44]==1 && rope[45]==0 && rope[1536]==1,"rope origin");
    Pixels grid(19*13*3);
    for(size_t i=0;i<grid.size();++i) grid[i]=uint8_t(59*i+131);
    // RGB sums from Pillow ImageOps.pad, including the two rounded passes.
    for(auto [width,height,expected]:std::array<std::array<int,3>,2>{{{13,15,44702},{29,39,221756}}}) {
        auto actual=pad(grid,19,13,width,height);
        require(std::accumulate(actual.begin(),actual.end(),0)==expected,"Pillow parity");
    }
}

void scheduler() {
    // For a constant velocity, x(t) = target + sigma(t)*velocity is an
    // analytic solution, including the zero-noise final predictor.
    UniPC a,b;
    auto start=float(UniPC::sigma(0));
    Vec x={1+2*start,1+3*start},y=x,velocity={2,3};
    for(int i=0;i<UniPC::steps;++i) {
        a.advance(x,velocity);
        b.advance(y,velocity);
        require(x==y && close(x[0],1+2*float(UniPC::sigma(i+1))) &&
                close(x[1],1+3*float(UniPC::sigma(i+1))),"UniPC constant flow");
    }
    // Diffusers 0.36.0, flow_shift=5. A constant velocity alone cannot
    // detect a swapped history or a missing second-order correction.
    constexpr int steps[]={999,992,985,978,969,961,952,942,931,920,
        908,895,882,867,850,833,813,792,768,742,713,681,644,603,555,499,434,356,262,146};
    require(UniPC::sigma(30)==0 && std::abs(UniPC::sigma(0)-4.995/4.996)<1e-12,"initial sigma");
    UniPC changing;
    Vec z={.25f};
    for(int i=0;i<UniPC::steps;++i) {
        require(int(UniPC::sigma(i)*1000)==steps[i],"flow timestep");
        changing.advance(z,Vec{float(.1*i-.7)});
        if(i==0) require(close(z[0],.25479737f),"first predictor");
        if(i==14) require(close(z[0],.22056200f),"middle corrector");
        if(i==29) require(close(z[0],-1.2906668f),"terminal flow");
    }
}

void cancellation() {
    Progress p;
    p.cancel=true;
    bool stopped=false;
    try {
        Json meta;
        dr::gen::video({},Json{},544,544,9,{},0,0,{},p,meta);
    } catch(const dr::service::Error&) {stopped=true;}
    require(stopped,"model lookup before cancellation");
}

void stage_progress() {
    Progress p;
    Json meta;
    Conditions c;
    const Shape shape{68,68,3};
    const Path missing="skyreels_test_no_checkpoint";
    auto check=[&](const char* stage,int total,auto fn) {
        // Stop on the first file access, before any projection. The server
        // must already report the new stage and never the previous 9/9.
        p.completed=p.total.load();
        bool stopped=false;
        try {fn();} catch(const std::runtime_error&) {stopped=true;}
        const auto current=p.snapshot();
        require(stopped && std::string_view(current.stage)==stage && current.completed==0 && current.total==total,
                string("stale progress in ")+stage);
    };
    check("umt5",24,[&]{encode_text(missing,"",c,p,meta);});
    check("clip",31,[&]{encode_image(missing,{},544,544,p);});
    check("vae_encode",9,[&]{encode_vae(missing,shape,{},p);});
    check("diffusion",30,[&]{diffuse(missing,shape,c,42,p,meta);});
    check("vae_decode",9,[&]{decode_vae(missing,shape,{},{},p);});
}

void replay_inputs() {
    const Vec expected={.40402609f,-1.3419671f,.12913108f,.29053143f,
                        .14650860f,-.77620959f,-.83114046f,-.57907993f};
    auto a=noise(8,42),b=noise(8,43);
    require(a!=b && a==noise(8,42),"request-local RNG");
    require(replay::errors(a,expected).at("within_unit_tolerance")==true,"NumPy noise parity");
    a[5]+=1;
    auto err=replay::errors(a,expected);
    require(err.at("first_excess")==5 && err.at("exceedances")==1 &&
            err.at("within_relative_l2")==false,"full tensor mismatch location");
    for(auto [ms,n,m]:std::array<std::array<int,3>,4>{{{250,3468,6120},{1000,8092,14280},
                                                        {2000,15028,26520},{4000,28900,51000}}}) {
        int t=1+(dr::service::frame_count(ms).inference-1)/4;
        require(Shape{68,68,t}.tokens()==n && Shape{68,120,t}.tokens()==m &&
                Shape{120,68,t}.tokens()==m,"replay token counts");
    }
}

// 67 keys ensure a nonempty last tile even for a forced 64-key split.
// Compare every row to a double-precision softmax over the full key axis.
void attention_edges() {
    constexpr int keys=67,dim=4,heads=2,d=dim*heads;
    auto k=noise(keys*d,77),v=noise(keys*d,88),q=noise(3*d,99);
    Vec expected(q.size());
    for(int r=0;r<3;++r) for(int h=0;h<heads;++h) {
        std::array<double,dim> weighted{};
        double sum=0;
        for(int j=0;j<keys;++j) {
            double logit=0;
            for(int u=0;u<dim;++u)
                logit+=double(q[r*d+h*dim+u])*k[j*d+h*dim+u];
            double factor=std::exp(logit*.5);
            sum+=factor;
            for(int u=0;u<dim;++u) weighted[u]+=factor*v[j*d+h*dim+u];
        }
        for(int u=0;u<dim;++u) expected[r*d+h*dim+u]=float(weighted[u]/sum);
    }
    for(int n:{4095,4096,4097}) {
        Vec query(size_t(n)*d);
        for(size_t i=0;i<query.size();++i) query[i]=q[i%q.size()];
        Progress p;
        auto y=attend(p,query,k,v,heads,dim);
        for(size_t i=0;i<y.size();++i)
            require(close(y[i],expected[i%expected.size()]),"query boundary or softmax partition");
    }
}

// Stage 0. Exercise the real 544x544, 9-frame attention shape without
// allocating a dense attention matrix. Optionally inspect the installed
// tokenizer and largest text-encoder shard, independently of generation.
void probe(const Path& root,bool cuda) {
    using namespace dr;
    Json report;
    if(!root.empty()) {
        auto tokenizer=read(root/"tokenizer/tokenizer.json");
        require(tokenize(tokenizer,"The train slowly moves to the right. Fixed camera.")==
                std::vector<int>({517,18111,143546,124850,315,312,4170,274,273,131759,5823,274,1}),
                "reference token ids");
        require(tokenize(tokenizer,"비가 그친 역.")==std::vector<int>({4359,925,2453,33196,50639,274,1}),
                "Korean token ids");
        require(tokenize(tokenizer,"a <extra_id_0> b")==std::vector<int>({289,273,256299,748,1}),
                "sentinel token ids");
        report["tokenizer_verified"]=true;
        const auto file=root/"text_encoder/model-00004-of-00005.safetensors";
        if(std::filesystem::exists(file)) {
            auto start=service::Clock::now();
            safetensors::ModelIndex shard(file);
            require(shard.file_size()==4999880704ull,"largest text shard size");
            report["map_ms"]=service::elapsed(start);
            double sum=0;
            for(auto& tensor:shard.tensors()) {
                auto data=tensor.view.floats();
                for(size_t i=0;i<data.size();i+=1024) sum+=data[i];
            }
            require(std::isfinite(sum),"invalid sample in mapped shard");
            report["sampled_shard_bytes"]=shard.file_size();
            report["map_and_touch_ms"]=service::elapsed(start);
        } else report["sampled_shard_bytes"]=0;
    }
    const int n=Shape{68,68,3}.tokens();
    Vec q(n*1536),k(q.size()),v(q.size());
    for(size_t i=0;i<q.size();++i) {
        q[i]=float(i%127)/127;
        k[i]=float(i%97)/97;
        v[i]=float(i%89)/89;
    }
    auto run=[&](tensor::Device device,const char* timing) {
        Progress p;
        tensor::configure(device);
        tensor::Workspace workspace([&]{p.check();});
        auto start=service::Clock::now();
        auto y=attend(p,q,k,v,12,128);
        report[timing]=service::elapsed(start);
        return y;
    };
    auto out=run(tensor::Device::Cpu,"cpu_attention_ms");
    report["shape"]={n,12,128};
    report["output_0"]=out[0];
    require(std::all_of(out.begin(),out.end(),[](float x){return x>0 && x<1;}),"attention output");
    if(cuda) {
        auto gpu=run(tensor::Device::Cuda,"cuda_attention_ms");
        auto stats=tensor::counters();
        require(stats.gpu_attention>0,"CUDA attention not exercised");
        float max_error=0;
        double sq=0,norm=0;
        for(size_t i=0;i<out.size();++i) {
            if(!close(gpu[i],out[i]))
                throw std::runtime_error("CUDA attention mismatch at "+std::to_string(i));
            float diff=gpu[i]-out[i];
            max_error=std::max(max_error,std::abs(diff));
            sq+=double(diff)*diff;
            norm+=double(out[i])*out[i];
        }
        report["max_abs"]=max_error;
        report["relative_l2"]=std::sqrt(sq/norm);
        report["gpu_calls"]=stats.gpu_attention;
        report["h2d_bytes"]=stats.h2d;
        report["d2h_bytes"]=stats.d2h;
        report["peak_workspace"]=stats.peak_workspace;
        Progress p;
        tensor::Workspace workspace([&]{p.check();});
        attention_edges();
        report["query_boundaries_verified"]=true;
    }
    std::cout<<report.dump()<<'\n';
}
}

int main(int argc,char** argv) {
    try {
        if(argc>1 && std::string_view(argv[1])=="--replay") {
            replay::run(argc,argv);
            return 0;
        }
        tokenizer();
        geometry();
        scheduler();
        cancellation();
        stage_progress();
        replay_inputs();
        dr::tensor::configure(dr::tensor::Device::Cpu);
        attention_edges();
        if(argc>1 && std::string_view(argv[1])=="--probe") {
            bool cuda=argc>2 && std::string_view(argv[2])=="--cuda";
            int arg=cuda?3:2;
            probe(argc>arg?Path(argv[arg]):Path{},cuda);
        }
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
    return 0;
}
