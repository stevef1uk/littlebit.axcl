#include <axcl.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
constexpr size_t H=1792, SLOT=256, CAP=1023, VOCAB=151936;
void ck(axclError e,const char* s){if(e) throw runtime_error(string(s)+": "+to_string(e));}
struct Buffer {void* p=nullptr; size_t n; explicit Buffer(size_t z):n(z){ck(axclrtMalloc(&p,n,AXCL_MEM_MALLOC_HUGE_FIRST),"malloc");} ~Buffer(){if(p)axclrtFree(p);} Buffer(const Buffer&)=delete; void zero(){ck(axclrtMemset(p,0,n),"zero");} void put(const void* x){ck(axclrtMemcpy(p,x,n,AXCL_MEMCPY_HOST_TO_DEVICE),"upload");} void get(void* x){ck(axclrtMemcpy(x,p,n,AXCL_MEMCPY_DEVICE_TO_HOST),"download");}};
void copy(Buffer& d,size_t off,Buffer& s,size_t n){if(off+n>d.n||n>s.n)throw runtime_error("copy bounds");ck(axclrtMemcpy(static_cast<char*>(d.p)+off,s.p,n,AXCL_MEMCPY_DEVICE_TO_DEVICE),"D2D");}
struct Model {
 uint64_t id=0,ctx=0; bool loaded=false; unsigned group=0; axclrtEngineIOInfo info=nullptr; axclrtEngineIO io=nullptr;
 vector<unique_ptr<Buffer>> in,out; vector<string> names;
 ~Model(){if(io)axclrtEngineDestroyIO(io);if(info&&loaded)axclrtEngineDestroyIOInfo(info);if(loaded)axclrtEngineUnload(id);}
 void load(const string& path){cerr<<"Loading "<<path<<endl;ck(axclrtEngineLoadFromFile(path.c_str(),&id),"load");loaded=true;ck(axclrtEngineCreateContext(id,&ctx),"context");ck(axclrtEngineGetIOInfo(id,&info),"info");allocate();}
 void allocate(){ck(axclrtEngineCreateIO(info,&io),"io");
 for(int o=0;o<2;++o){auto& a=o?out:in;auto count=o?axclrtEngineGetNumOutputs(info):axclrtEngineGetNumInputs(info);for(uint32_t i=0;i<count;++i){size_t n=o?axclrtEngineGetOutputSizeByIndex(info,group,i):axclrtEngineGetInputSizeByIndex(info,group,i);if(!n)throw runtime_error("empty tensor");a.emplace_back(new Buffer(n));ck(o?axclrtEngineSetOutputBufferByIndex(io,i,a.back()->p,n):axclrtEngineSetInputBufferByIndex(io,i,a.back()->p,n),"bind");axclrtEngineDataType t{};ck(o?axclrtEngineGetOutputDataType(info,i,&t):axclrtEngineGetInputDataType(info,i,&t),"dtype");cerr<<(o?"OUT ":"IN ")<<(o?axclrtEngineGetOutputNameByIndex(info,i):axclrtEngineGetInputNameByIndex(info,i))<<" bytes="<<n<<" dtype="<<int(t)<<endl;}}}
 void borrow(Model& owner,unsigned g){id=owner.id;ctx=owner.ctx;info=owner.info;group=g;allocate();}
 void contract(bool output,const vector<string>& ns,const vector<size_t>& sizes){auto& a=output?out:in;if(a.size()!=ns.size())throw runtime_error("count");for(size_t i=0;i<a.size();++i){string name=output?axclrtEngineGetOutputNameByIndex(info,i):axclrtEngineGetInputNameByIndex(info,i);axclrtEngineDataType dt{};ck(output?axclrtEngineGetOutputDataType(info,i,&dt):axclrtEngineGetInputDataType(info,i,&dt),"contract dtype");if(int(dt)!=(name=="indices"?8:14)||name!=ns[i]||a[i]->n!=sizes[i])throw runtime_error("contract "+name);}}
 void bind(size_t i, Buffer& b){if(in.at(i)->n!=b.n)throw runtime_error("bind size");ck(axclrtEngineSetInputBufferByIndex(io,i,b.p,b.n),"bind shared");}
 void run(){ck(axclrtEngineExecute(id,ctx,group,io),"execute");}
};
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>
#include <cmath>
#include <sstream>
struct Mapping {int fd=-1; size_t n=0; const unsigned char* p=nullptr; Mapping(const string& path,size_t expected){fd=open(path.c_str(),O_RDONLY);if(fd<0)throw runtime_error("embedding open");struct stat st{};if(fstat(fd,&st)||size_t(st.st_size)!=expected){close(fd);throw runtime_error("embedding size");}n=expected;void* q=mmap(nullptr,n,PROT_READ,MAP_PRIVATE,fd,0);close(fd);fd=-1;if(q==MAP_FAILED)throw runtime_error("mmap");p=static_cast<const unsigned char*>(q);}~Mapping(){if(p)munmap(const_cast<unsigned char*>(p),n);}};
void slice(Buffer& d,size_t doff,Buffer& s,size_t soff,size_t n){if(doff+n>d.n||soff+n>s.n)throw runtime_error("slice bounds");ck(axclrtMemcpy(static_cast<char*>(d.p)+doff,static_cast<char*>(s.p)+soff,n,AXCL_MEMCPY_DEVICE_TO_DEVICE),"slice");}
struct Decoder {
 size_t h,slot,cap,vocab; unsigned pos=0; Mapping emb; vector<unsigned> valid; vector<unique_ptr<Model>> layers,wide; Model head; vector<uint16_t> logits; unsigned width,pcap;
 Decoder(string dir,bool target,vector<unsigned> ids):h(target?7168:1792),slot(target?1024:256),cap(target?2047:1023),vocab(target?152064:151936),emb(dir+"/model.embed_tokens.weight.bfloat16.bin",h*vocab),valid(move(ids)),width(target?4:128),pcap(target?512:0){
 try {for(unsigned i=0;i<(target?28:24);++i){auto m=make_unique<Model>();m->load(dir+"/qwen2_p"+(target?"4":"128")+"_l"+to_string(i)+"_together.axmodel");m->contract(false,{"K_cache","V_cache","indices","input","mask"},{cap*slot,cap*slot,4,h,(cap+1)*2});m->contract(true,{"K_cache_out","V_cache_out","output"},{slot,slot,h});layers.push_back(move(m));auto w=make_unique<Model>();w->borrow(*layers.back(),target?4:1);w->contract(false,{"K_cache","V_cache","indices","input","mask"},{target?pcap*slot:h,target?pcap*slot:h,width*4,width*h,width*(pcap+width)*2});w->contract(true,{"K_cache_out","V_cache_out","output"},{width*slot,width*slot,width*h});wide.push_back(move(w));}
 head.load(dir+"/qwen2_post.axmodel");head.contract(false,{"input"},{h});head.contract(true,{"output"},{vocab*2});logits.resize(vocab);for(auto* list:{&layers,&wide})for(size_t i=1;i<list->size();++i){auto& m=*(*list)[i];m.bind(2,*(*list)[0]->in[2]);m.bind(4,*(*list)[0]->in[4]);m.bind(3,*(*list)[i-1]->out[2]);}head.bind(0,*layers.back()->out[2]);reset();}catch(...){detach();throw;}}
 void detach(){if(head.io){axclrtEngineDestroyIO(head.io);head.io=nullptr;}for(auto* list:{&wide,&layers})for(auto& m:*list)if(m->io){axclrtEngineDestroyIO(m->io);m->io=nullptr;}}
 ~Decoder(){detach();}
 void reset(){pos=0;for(auto& m:layers){m->in[0]->zero();m->in[1]->zero();}for(auto& m:wide){m->in[0]->zero();m->in[1]->zero();}}
 const unsigned char* row(unsigned t){if(t>=vocab)throw runtime_error("token range");return emb.p+t*h;}
 unsigned predict(){head.run();head.out[0]->get(logits.data());float best=-INFINITY;unsigned token=0;bool found=false;for(auto t:valid){uint32_t bits=uint32_t(logits.at(t))<<16;float f;memcpy(&f,&bits,4);if(!isfinite(f))throw runtime_error("nonfinite logits");if(!found||f>best){best=f;token=t;found=true;}}if(!found)throw runtime_error("empty vocabulary");return token;}
 unsigned decode(unsigned t,bool cache_only=false){if(pos>=cap)throw runtime_error("decode capacity");vector<uint16_t> mask(cap+1,0xC780);fill(mask.begin(),mask.begin()+pos,0);mask.back()=0;layers[0]->in[2]->put(&pos);layers[0]->in[4]->put(mask.data());layers[0]->in[3]->put(row(t));for(auto& m:layers){m->run();for(int k=0;k<2;++k)slice(*m->in[k],pos*slot,*m->out[k],0,slot);}++pos;if(cache_only)return 0;head.bind(0,*layers.back()->out[2]);return predict();}
 unsigned wide_head(unsigned r){head.bind(0,*head.in[0]);slice(*head.in[0],0,*wide.back()->out[2],r*h,h);return predict();}
 void commit(unsigned count){if(pos+count>cap)throw runtime_error("commit capacity");for(size_t i=0;i<layers.size();++i)for(int k=0;k<2;++k)slice(*layers[i]->in[k],pos*slot,*wide[i]->out[k],0,count*slot);pos+=count;}
 void batch(const vector<unsigned>& ids){if(ids.empty()||ids.size()>width||pos>pcap)throw runtime_error("batch bounds");vector<unsigned> indices(width);vector<uint16_t> mask(width*(pcap+width),0xC780);vector<unsigned char> hidden(width*h,0);for(unsigned r=0;r<width;++r){indices[r]=pos+r;auto start=mask.begin()+r*(pcap+width);fill(start,start+pos,0);fill(start+pcap,start+pcap+r+1,0);if(r<ids.size())memcpy(hidden.data()+r*h,row(ids[r]),h);}wide[0]->in[2]->put(indices.data());wide[0]->in[4]->put(mask.data());wide[0]->in[3]->put(hidden.data());for(size_t i=0;i<wide.size();++i){if(pcap&&pos)for(int k=0;k<2;++k)slice(*wide[i]->in[k],0,*layers[i]->in[k],0,pos*slot);wide[i]->run();}}
 unsigned prefill(const vector<unsigned>& ids){reset();if(ids.empty()||ids.size()>cap)throw runtime_error("prompt capacity");unsigned p=0;size_t start=0;if(!pcap){size_t n=min(ids.size(),size_t(width));batch(vector<unsigned>(ids.begin(),ids.begin()+n));commit(n);start=n;if(n==ids.size())return wide_head(n-1);}for(size_t i=start;i<ids.size();++i)p=decode(ids[i],i+1<ids.size());return p;}
};
bool stop(unsigned t){return t==151643||t==151645;}
vector<unsigned> generate(Decoder& target,Decoder& draft,const vector<unsigned>& prompt,unsigned limit,bool spec){auto prestart=chrono::steady_clock::now();unsigned pending=target.prefill(prompt),dp=0;bool ready=false;bool use=spec&&prompt.size()+4<=513;if(use)dp=draft.prefill(prompt);unsigned accepted_total=0,proposed_total=0;vector<unsigned> result;auto start=chrono::steady_clock::now();auto emit=[&](unsigned t){if(!stop(t)&&result.size()<limit){result.push_back(t);cout<<"TOKEN "<<t<<endl;}};while(result.size()<limit&&!stop(pending)&&target.pos<target.cap){if(!use||target.pos+4>513||pending>=draft.vocab){emit(pending);if(result.size()<limit)pending=target.decode(pending);use=false;continue;}unsigned prefix=target.pos;if(!ready)dp=draft.decode(pending);vector<unsigned> candidates{pending};for(int i=0;i<3;++i){candidates.push_back(dp);if(i<2)dp=draft.decode(dp);}proposed_total+=3;target.batch(candidates);unsigned accepted=0,next=0;bool ended=false;for(unsigned i=0;i<4;++i){next=target.wide_head(i);if(i==3||next!=candidates[i+1])break;++accepted;if(stop(next)){ended=true;break;}}accepted_total+=accepted;target.commit(accepted+1);for(unsigned i=0;i<=accepted;++i)emit(candidates[i]);if(ended||result.size()>=limit)break;pending=next;if(stop(pending))break;if(accepted==3){draft.decode(candidates[3],true);ready=false;}else if(pending<draft.vocab){draft.pos=prefix+accepted+1;dp=draft.decode(pending);ready=true;}else use=false;}
 double sec=chrono::duration<double>(chrono::steady_clock::now()-start).count();cout<<"DONE "<<result.size()<<" "<<sec<<" "<<chrono::duration<double>(start-prestart).count()<<" "<<accepted_total<<" "<<proposed_total<<" "<<(result.size()>=limit?"token_limit":target.pos>=target.cap?"context_limit":"EOS")<<endl;return result;}
vector<unsigned> read_ids(string path){ifstream f(path);vector<unsigned> v;unsigned x;while(f>>x)v.push_back(x);if(v.empty()||!f.eof())throw runtime_error("invalid ids file");return v;}
int main(int argc,char** argv){if(argc!=5){cerr<<"usage: native TARGET DRAFT TARGET_IDS DRAFT_IDS\n";return 1;}bool init=false,engine=false;int rc=0;try{ck(axclInit(nullptr),"init");init=true;axclrtDeviceList d{};ck(axclrtGetDeviceList(&d),"devices");if(!d.num)throw runtime_error("no device");ck(axclrtSetDevice(d.devices[0]),"device");ck(axclrtEngineInit(AXCL_VNPU_DISABLE),"engine");engine=true;{Decoder target(argv[1],true,read_ids(argv[3])),draft(argv[2],false,read_ids(argv[4]));cout<<"READY"<<endl;string line;while(getline(cin,line)){if(line=="QUIT")break;istringstream s(line);unsigned mode,limit,t;if(!(s>>mode>>limit)||mode>1||!limit)throw runtime_error("request");vector<unsigned> ids;while(s>>t)ids.push_back(t);if(!s.eof())throw runtime_error("request tokens");generate(target,draft,ids,limit,mode==1);}}}catch(const exception& e){cerr<<e.what()<<endl;rc=1;}if(engine)axclrtEngineFinalize();if(init)axclFinalize();return rc;}
