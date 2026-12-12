#include "decoder.h"
#include "tensor/ops.h"

#include <algorithm>
#include <cmath>

namespace dr::gen::tts {
// Causal conv has stride=1. A transposed conv produces stride phases at
// once, each depending on the current and (for kernel=2*stride) previous row.
// This omits the right-padded tail and never inserts zero rows on the time axis.
Vec convolution(const Vec& x,std::span<const float> w,std::span<const float> bias,
                int in,int kernel,int dilation,int stride,Progress& progress) {
    const int out=int(bias.size());
    if(in<=0 || out<=0 || kernel<=0 || stride<=0 || kernel%stride || dilation<=0 ||
       x.empty() || x.size()%in || w.size()!=size_t(in)*out*kernel)
        throw std::runtime_error("Qwen3-TTS convolution shape");
    const int taps=kernel/stride,cols=taps*in,channels=stride*out,rows=int(x.size()/in);
    Vec packed(w.size()),b(channels),y(size_t(rows)*channels);
    for(int j=0;j<channels;++j) {
        int phase=j/out,c=j%out;
        b[j]=bias[c];
        for(int i=0;i<in;++i) for(int k=0;k<taps;++k) {
            size_t src=stride==1?(size_t(c)*in+i)*kernel+k:
                (size_t(i)*out+c)*kernel+(taps-1-k)*stride+phase;
            packed[size_t(j)*cols+k*in+i]=w[src];
        }
    }
    // Bound im2col and stop between tiles even on a long final waveform.
    const int tile=std::min(rows,std::max(1,(16*1024*1024)/cols));
    Vec patch(taps>1?size_t(tile)*cols:0);
    for(int start=0;start<rows;start+=tile) {
        progress.check();
        const int count=std::min(rows-start,tile);
        if(taps>1) for(int r=0;r<count;++r) for(int k=0;k<taps;++k) {
            const int t=start+r-(taps-1-k)*dilation;
            auto dst=patch.data()+size_t(r)*cols+k*in;
            if(t<0) std::fill_n(dst,in,0.f);
            else std::copy_n(x.data()+size_t(t)*in,in,dst);
        }
        tensor::linear(taps>1?patch.data():x.data()+size_t(start)*in,packed.data(),b.data(),
                       y.data()+size_t(start)*channels,count,cols,channels);
    }
    return y;
}

namespace {
struct Codec {
    const Weights& w;
    Progress& progress;
    std::span<const float> params(const std::string& key,const Shape& shape) const {
        return checked(w,"decoder."+key,shape).floats();
    }
    Vec quantize(std::span<const Frame> codes,int start,int end) const {
        const std::string part=start?"quantizer.rvq_rest.":"quantizer.rvq_first.";
        Vec z(codes.size()*256);
        for(int group=start;group<end;++group) {
            progress.check();
            auto prefix=part+"vq.layers."+std::to_string(group-start)+"._codebook.";
            auto usage=params(prefix+"cluster_usage",{2048});
            auto sums=params(prefix+"embedding_sum",{2048,256});
            for(size_t r=0;r<codes.size();++r) {
                const int id=codes[r][group];
                if(id<0 || id>=2048) throw std::runtime_error("Qwen3-TTS invalid codec ID");
                float n=std::max(usage[id],1e-5f);
                for(int i=0;i<256;++i) z[r*256+i]+=sums[id*256+i]/n;
            }
        }
        auto proj=params(part+"output_proj.weight",{512,256,1});
        Vec result(codes.size()*512);
        tensor::linear(z.data(),proj.data(),nullptr,result.data(),int(codes.size()),256,512);
        return result;
    }
    Vec conv(const Vec& x,const std::string& key,int in,int out,int kernel,int dilation=1,int stride=1) const {
        progress.check();
        Shape shape{size_t(out),size_t(in),size_t(kernel)};
        if(stride>1) std::swap(shape[0],shape[1]);
        return convolution(x,params(key+".conv.weight",shape),params(key+".conv.bias",{size_t(out)}),
                           in,kernel,dilation,stride,progress);
    }
    Vec snake(Vec x,const std::string& key,int n) const {
        auto a=params(key+".alpha",{size_t(n)}),b=params(key+".beta",{size_t(n)});
        Vec alpha(n),inv(n);
        for(int i=0;i<n;++i) {
            alpha[i]=std::exp(a[i]);
            inv[i]=1.f/(std::exp(b[i])+1e-9f);
        }
        for(size_t t=0;t<x.size();t+=n) {
            if(t%65536==0) progress.check();
            for(int i=0;i<n;++i) {
                float s=std::sin(x[t+i]*alpha[i]);
                x[t+i]+=s*s*inv[i];
            }
        }
        return x;
    }
    void convnext(Vec& x,const std::string& key) const {
        constexpr size_t n=1024;
        auto filter=params(key+"dwconv.conv.weight",{n,1,7});
        auto b=params(key+"dwconv.conv.bias",{n});
        Vec y(x.size());
        for(size_t t=0;t<x.size()/n;++t) for(size_t i=0;i<n;++i) {
            float sum=b[i];
            for(size_t d=0;d<=std::min(t,size_t(6));++d) sum+=x[(t-d)*n+i]*filter[i*7+6-d];
            y[t*n+i]=sum;
        }
        tensor::layer_norm(y.data(),params(key+"norm.weight",{n}).data(),params(key+"norm.bias",{n}).data(),
                           y.data(),int(y.size()/n),int(n),1e-6f);
        y=dense(w,"decoder."+key+"pwconv1",y,n,4*n,true);
        for(float& v:y) v*=0.5f*(1.f+std::erf(v*0.7071067811865475f));
        y=dense(w,"decoder."+key+"pwconv2",y,4*n,n,true);
        auto gamma=params(key+"gamma",{n});
        for(size_t i=0;i<x.size();++i) x[i]+=y[i]*gamma[i%n];
    }
    Vec chunk(const Json& config,std::span<const Frame> codes) const {
        Vec z=quantize(codes,0,1);
        add(z,quantize(codes,1,16));
        z=conv(z,"pre_conv",512,1024,3);
        z=dense(w,"decoder.pre_transformer.input_proj",z,1024,512,true);
        Decoder transformer(w,"decoder.pre_transformer.",config);
        z=transformer.forward(std::move(z),progress);
        z=dense(w,"decoder.pre_transformer.output_proj",z,512,1024,true);
        for(int i=0;i<2;++i) {
            auto name="upsample."+std::to_string(i)+".";
            z=conv(z,name+"0",1024,1024,2,1,2);
            convnext(z,name+"1.");
        }
        z=conv(z,"decoder.0",1024,1536,7);
        int width=1536;
        for(int i=0;i<4;++i) {
            const auto key="decoder."+std::to_string(i+1)+".block.";
            const int stride=config.at("upsample_rates").at(i);
            z=snake(std::move(z),key+"0",width);
            z=conv(z,key+"1",width,width/2,2*stride,1,stride);
            width/=2;
            for(int j=0,dilation=1;j<3;++j,dilation*=3) {
                const auto unit=key+std::to_string(2+j)+".";
                Vec y=snake(z,unit+"act1",width);
                y=conv(y,unit+"conv1",width,width,7,dilation);
                y=snake(std::move(y),unit+"act2",width);
                add(z,conv(y,unit+"conv2",width,width,1));
            }
        }
        z=snake(std::move(z),"decoder.5",width);
        return conv(z,"decoder.6",width,1,7);
    }
};
}

Vec decode(const Weights& codec,const Json& config,std::span<const Frame> frames,Progress& progress) {
    const Json& c=config.at("decoder_config");
    const int rate=config.at("decode_upsample_rate");
    if(frames.empty() || rate!=1920 || config.at("output_sample_rate")!=24000 ||
        c.at("upsample_rates")!=Json::array({8,5,4,3}) || c.at("upsampling_ratios")!=Json::array({2,2}) ||
        c.at("num_quantizers")!=16 || c.at("codebook_size")!=2048)
        throw std::runtime_error("Qwen3-TTS unsupported speech tokenizer");
    Codec model{codec,progress};
    Vec wave;
    wave.reserve(frames.size()*rate);
    for(size_t start=0;start<frames.size();start+=300) {
        const auto context=std::min<size_t>(25,start);
        const auto count=std::min<size_t>(300,frames.size()-start);
        auto output=model.chunk(c,frames.subspan(start-context,count+context));
        if(output.size()!=(count+context)*rate) throw std::runtime_error("Qwen3-TTS length mismatch");
        wave.insert(wave.end(),output.begin()+context*rate,output.end());
    }
    return wave;
}
}
