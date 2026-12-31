// Blank-slate self-play chess: rules + alpha-beta + a tiny learned net. No piece values anywhere.
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
using U=uint64_t; using Rng=std::mt19937_64; using std::string; using std::vector;
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static inline int lsb(U b){return std::countr_zero(b);}
// ---------- board ----------
enum{P,N,B,R,Q,K};
static U NA[64],KA[64],PA[2][64],RAY[8][64],Z[2][6][64],ZC[16],ZE[65],ZS;
static const int DF[8]={0,1,1,-1,0,-1,-1,1},DR[8]={1,0,1,1,-1,0,-1,-1}; // first four go up
static void init(){
  Rng r(1);
  for(int s=0;s<64;s++){int f=s%8,k=s/8;
    auto add=[&](U&b,int df,int dr){int x=f+df,y=k+dr;if(x>=0&&x<8&&y>=0&&y<8)b|=1ULL<<(y*8+x);};
    for(int a:{-2,-1,1,2})for(int b:{-2,-1,1,2})if(std::abs(a)!=std::abs(b))add(NA[s],a,b);
    for(int d=0;d<8;d++){add(KA[s],DF[d],DR[d]);for(int i=1;i<8;i++)add(RAY[d][s],DF[d]*i,DR[d]*i);}
    add(PA[0][s],-1,1);add(PA[0][s],1,1);add(PA[1][s],-1,-1);add(PA[1][s],1,-1);
    for(int c=0;c<2;c++)for(int p=0;p<6;p++)Z[c][p][s]=r();}
  for(auto&z:ZC)z=r(); for(auto&z:ZE)z=r(); ZS=r();
}
static inline U ray(int d,int s,U occ){U a=RAY[d][s],b=a&occ;if(b){int t=d<4?lsb(b):63-std::countl_zero(b);a^=RAY[d][t];}return a;}
static inline U rookA(int s,U o){return ray(0,s,o)|ray(1,s,o)|ray(4,s,o)|ray(5,s,o);}
static inline U bishA(int s,U o){return ray(2,s,o)|ray(3,s,o)|ray(6,s,o)|ray(7,s,o);}
using Move=uint16_t; // from | to<<6 | promo<<12
struct Moves{Move m[256];int n=0;void add(int f,int t,int p=0){m[n++]=Move(f|t<<6|p<<12);}};
struct Board{
  U bb[2][6]={},occ[2]={},key=0; int8_t sq[64]; int stm=0,cr=0,ep=64,half=0;
  void put(int c,int p,int s){bb[c][p]|=1ULL<<s;occ[c]|=1ULL<<s;sq[s]=int8_t(c*6+p);key^=Z[c][p][s];}
  void rem(int s){int c=sq[s]/6,p=sq[s]%6;bb[c][p]&=~(1ULL<<s);occ[c]&=~(1ULL<<s);key^=Z[c][p][s];sq[s]=-1;}
  void set(const string&fen){
    *this=Board{};std::memset(sq,-1,64);std::istringstream in(fen);string pl,s,c,e;in>>pl>>s>>c>>e;half=0;in>>half;
    int f=0,r=7;const string L="PNBRQKpnbrqk";
    for(char ch:pl){if(ch=='/'){f=0;r--;}else if(ch>='1'&&ch<='8')f+=ch-'0';else{int i=int(L.find(ch));put(i/6,i%6,r*8+f);f++;}}
    stm=s=="b";if(stm)key^=ZS;
    for(char ch:c){if(ch=='K')cr|=1;if(ch=='Q')cr|=2;if(ch=='k')cr|=4;if(ch=='q')cr|=8;}
    ep=(e.size()==2)?(e[0]-'a')+(e[1]-'1')*8:64;key^=ZC[cr]^ZE[ep];
  }
  bool attacked(int s,int by)const{U o=occ[0]|occ[1];
    return (PA[by^1][s]&bb[by][P])||(NA[s]&bb[by][N])||(KA[s]&bb[by][K])||(bishA(s,o)&(bb[by][B]|bb[by][Q]))||(rookA(s,o)&(bb[by][R]|bb[by][Q]));}
  bool inCheck()const{return attacked(lsb(bb[stm][K]),stm^1);}
  void gen(Moves&L,bool capsOnly)const{
    int us=stm;U o=occ[0]|occ[1],them=occ[us^1],mask=capsOnly?them:~occ[us];
    for(U b=bb[us][P];b;b&=b-1){int f=lsb(b),up=us?-8:8,t=f+up;bool pr=(t<8||t>=56);
      auto add=[&](int to){if(pr)for(int p:{Q,R,B,N})L.add(f,to,p);else L.add(f,to);};
      for(U c=PA[us][f]&(them|(ep<64?1ULL<<ep:0));c;c&=c-1)add(lsb(c));
      if(!(o>>t&1)&&(!capsOnly||pr)){add(t);if(f/8==(us?6:1)&&!(o>>(t+up)&1)&&!capsOnly)L.add(f,t+up);}}
    for(int p=N;p<=K;p++)for(U b=bb[us][p];b;b&=b-1){int f=lsb(b);
      U a=p==N?NA[f]:p==K?KA[f]:p==B?bishA(f,o):p==R?rookA(f,o):rookA(f,o)|bishA(f,o);
      for(a&=mask;a;a&=a-1)L.add(f,lsb(a));}
    if(!capsOnly){int base=us?56:0,e=base+4,opp=us^1;
      if((cr>>(2*us)&1)&&!(o&(3ULL<<(base+5)))&&!attacked(e,opp)&&!attacked(e+1,opp))L.add(e,e+2);
      if((cr>>(2*us)&2)&&!(o&(7ULL<<(base+1)))&&!attacked(e,opp)&&!attacked(e-1,opp))L.add(e,e-2);}
  }
  bool make(Move m){ // returns false if illegal
    int f=m&63,t=m>>6&63,pr=m>>12,us=stm,p=sq[f]%6;bool cap=sq[t]>=0;
    key^=ZC[cr]^ZE[ep];
    if(cap)rem(t);
    if(p==P&&t==ep){rem(t+(us?8:-8));cap=true;}
    rem(f);put(us,pr?pr:p,t);
    if(p==K&&std::abs(t-f)==2){int rf=t>f?f+3:f-4,rt=(f+t)/2;rem(rf);put(us,R,rt);}
    ep=64;if(p==P&&std::abs(t-f)==16)ep=(f+t)/2;
    auto lose=[&](int s){if(s==4)cr&=~3;if(s==60)cr&=~12;if(s==7)cr&=~1;if(s==0)cr&=~2;if(s==63)cr&=~4;if(s==56)cr&=~8;};
    lose(f);lose(t);
    half=(p==P||cap)?0:half+1;stm^=1;key^=ZC[cr]^ZE[ep]^ZS;
    return !attacked(lsb(bb[us][K]),stm);
  }
  Moves legal()const{Moves a,L;gen(a,false);for(int i=0;i<a.n;i++){Board c=*this;if(c.make(a.m[i]))L.m[L.n++]=a.m[i];}return L;}
  bool dead()const{for(int c=0;c<2;c++)if(bb[c][P]|bb[c][R]|bb[c][Q])return false;return std::popcount(occ[0]|occ[1])<=3;}
};
static U perft(const Board&b,int d){Moves a;b.gen(a,false);U n=0;for(int i=0;i<a.n;i++){Board c=b;if(c.make(a.m[i]))n+=d==1?1:perft(c,d-1);}return n;}
static const char*START="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
static string uci(Move m){int f=m&63,t=m>>6&63,p=m>>12;string s={char('a'+f%8),char('1'+f/8),char('a'+t%8),char('1'+t/8)};if(p)s+=" nbrq"[p];return s;}
// ---------- network: 768 -> 640 -> 1, side-to-move view (492,801 params) ----------
constexpr int H=640,IN=768,NP=IN*H+H+H+1;
struct Net{
  vector<float>w=vector<float>(NP,0.f);
  void randomize(unsigned seed){Rng r(seed);std::uniform_real_distribution<float>d(-.05f,.05f);
    for(int i=0;i<IN*H;i++)w[i]=d(r);for(int i=0;i<H;i++)w[IN*H+i]=.1f;for(int i=IN*H+H;i<NP;i++)w[i]=0;}
  bool load(const string&p){FILE*f=fopen(p.c_str(),"rb");if(!f)return false;bool ok=fread(w.data(),4,NP,f)==NP;fclose(f);return ok;}
  void save(const string&p)const{FILE*f=fopen(p.c_str(),"wb");if(!f){perror(p.c_str());exit(1);}fwrite(w.data(),4,NP,f);fclose(f);}
  float forward(const uint16_t*ft,int n,float*acc)const{
    for(int h=0;h<H;h++)acc[h]=w[IN*H+h];
    for(int i=0;i<n;i++){const float*c=&w[ft[i]*H];for(int h=0;h<H;h++)acc[h]+=c[h];}
    float o=w[NP-1];for(int h=0;h<H;h++)o+=std::clamp(acc[h],0.f,1.f)*w[IN*H+H+h];
    return std::tanh(o);}
};
static int features(const Board&b,uint16_t*ft){int n=0;for(U o=b.occ[0]|b.occ[1];o;o&=o-1){int s=lsb(o),c=b.sq[s]/6,p=b.sq[s]%6;
  ft[n++]=uint16_t(((c!=b.stm)*6+p)*64+(b.stm?s^56:s));}return n;}
// ---------- search ----------
struct Search{
  const Net*net;int hist[2][4096]={};vector<U>path;double deadline=0;bool stop=false;U nodes=0;
  float eval(const Board&b){uint16_t ft[64];float acc[H];int n=features(b,ft);return net->forward(ft,n,acc);}
  bool rep(const Board&b,int times){int c=0;for(int i=int(path.size())-2,k=1;i>=0&&k<b.half;i-=2,k+=2)if(path[i]==b.key&&++c>=times)return true;return false;}
  float go(const Board&b,int d,float a,float beta,int ply,int q){
    if(deadline&&(++nodes&1023)==0&&now()>deadline)stop=true;
    if(stop)return 0;
    if(ply&&(b.half>=100||b.dead()||rep(b,1)))return 0;
    bool chk=b.inCheck(),quiet=d<=0&&!chk;
    if(d<=0&&(q>=2||ply>=40))return eval(b);
    float best=-3;
    if(quiet){best=eval(b);if(best>=beta)return best;a=std::max(a,best);}
    Moves L;b.gen(L,quiet);int sc[256];
    for(int i=0;i<L.n;i++)sc[i]=hist[b.stm][L.m[i]&4095]+(b.sq[L.m[i]>>6&63]>=0?1<<28:0);
    int legal=0;path.push_back(b.key);
    for(int i=0;i<L.n;i++){
      int j=i;for(int k=i+1;k<L.n;k++)if(sc[k]>sc[j])j=k;std::swap(sc[i],sc[j]);std::swap(L.m[i],L.m[j]);
      Board c=b;if(!c.make(L.m[i]))continue;legal++;
      float v=-go(c,d-1,-beta,-a,ply+1,d<=0?q+1:0);
      if(v>best)best=v;
      if(v>a){a=v;if(a>=beta){if(d>0)hist[b.stm][L.m[i]&4095]=std::min(hist[b.stm][L.m[i]&4095]+d*d,1<<27);break;}}}
    path.pop_back();
    if(!legal&&!quiet)return chk?-2.f+ply*.001f:0.f;
    return best;
  }
  // full-window root scores, used for exploration and play
  void root(const Board&b,const Moves&L,int depth,float*out){path.push_back(b.key);
    for(int i=0;i<L.n;i++){Board c=b;c.make(L.m[i]);out[i]=-go(c,depth-1,-3,3,1,0);}path.pop_back();}
  // Alpha-beta root for the match/UCI engine. root() above keeps full-window
  // scores for self-play exploration, but UCI only needs the best move.
  void root_ab(const Board&b,const Moves&L,int depth,int &best_i,float &best_v){
    float best=-3; int bi=0; path.push_back(b.key);
    for(int i=0;i<L.n;i++){
      Board c=b; if(!c.make(L.m[i]))continue;
      float v=-go(c,depth-1,-3,-best,1,0);
      if(stop)break;
      if(v>best){best=v;bi=i;}
    }
    path.pop_back(); best_i=bi; best_v=best;
  }
};
// ---------- games ----------
struct Pos{uint16_t ft[32];uint8_t n;float t;};
struct Game{vector<Pos>pos;int result=0;}; // +1 white wins
static Game selfplay(const Net&net,Rng&r,int depth){
  Game g;Board b;b.set(START);auto s=std::make_unique<Search>();s->net=&net;vector<float>val;vector<int>side;
  std::uniform_real_distribution<float>u(0,1);
  for(int ply=0;ply<300;ply++){
    Moves L=b.legal();if(!L.n){if(b.inCheck())g.result=b.stm?1:-1;break;}
    if(b.half>=100||b.dead()||s->rep(b,2))break;
    float sc[256];s->root(b,L,depth,sc);
    int best=int(std::max_element(sc,sc+L.n)-sc),pick=best;
    if(u(r)<(ply<30?.05f:.01f))pick=int(r()%L.n);
    else if(sc[best]<1.5f){float T=ply<30?.08f:.015f,p[256],sum=0;for(int i=0;i<L.n;i++)sum+=p[i]=std::exp((sc[i]-sc[best])/T);
      float x=u(r)*sum;for(pick=0;pick<L.n-1&&(x-=p[pick])>0;pick++);}
    Pos p;uint16_t ft[64];p.n=uint8_t(std::min(features(b,ft),32));std::copy(ft,ft+p.n,p.ft);
    g.pos.push_back(p);val.push_back(std::clamp(sc[best],-1.f,1.f));side.push_back(b.stm);
    s->path.push_back(b.key);b.make(L.m[pick]);
  }
  // TD(lambda): blend the final result with what search believed along the way
  float next=0;
  for(int i=int(g.pos.size())-1;i>=0;i--){
    float z=(i==int(g.pos.size())-1)?float(side[i]?-g.result:g.result):.2f*val[i]+.8f*(-next);
    g.pos[i].t=next=z;}
  return g;
}
// plays a vs b from random openings (each opening twice, colours swapped); returns score of a
static double match(const Net&a,const Net&b,int games,int depth,int threads,unsigned seed){
  std::atomic<int>next{0},pts{0};vector<std::thread>th;
  for(int t=0;t<threads;t++)th.emplace_back([&]{for(int g;(g=next++)<games;){
    Rng r(seed+g/2);Board bd;bd.set(START);
    for(int i=0;i<6;i++){Moves L=bd.legal();if(!L.n)break;bd.make(L.m[r()%L.n]);}
    auto sa=std::make_unique<Search>(),sb=std::make_unique<Search>();sa->net=&a;sb->net=&b;int aw=g&1,res=0;vector<U>seen;
    for(int ply=0;ply<300;ply++){Moves L=bd.legal();if(!L.n){if(bd.inCheck())res=bd.stm?1:-1;break;}
      Search&s=(bd.stm==aw)?*sa:*sb;s.path=seen;
      if(bd.half>=100||bd.dead()||s.rep(bd,2))break;
      float sc[256];s.root(bd,L,depth,sc);for(int i=0;i<L.n;i++)sc[i]+=float(r()%1000)*2e-6f;
      seen.push_back(bd.key);bd.make(L.m[std::max_element(sc,sc+L.n)-sc]);}
    pts+=1+(aw?-res:res);}});
  for(auto&t:th)t.join();
  return pts/(2.0*games);
}
// ---------- trainer ----------
struct Adam{vector<float>g=vector<float>(NP),m=vector<float>(NP),v=vector<float>(NP);long t=0;};
static float loss(const Net&n,const vector<Pos>&d){if(d.empty())return 0;double s=0;float acc[H];for(auto&p:d){float e=n.forward(p.ft,p.n,acc)-p.t;s+=e*e;}return float(s/d.size());}
static float step(Net&net,Adam&a,const vector<Pos>&buf,Rng&r,int bs){
  std::fill(a.g.begin(),a.g.end(),0.f);double L=0;float acc[H],d[H];
  for(int k=0;k<bs;k++){const Pos&p=buf[r()%buf.size()];float y=net.forward(p.ft,p.n,acc),e=y-p.t;L+=e*e;
    float go=2*e*(1-y*y)/bs;
    for(int h=0;h<H;h++){float act=std::clamp(acc[h],0.f,1.f);a.g[IN*H+H+h]+=go*act;d[h]=(acc[h]>0&&acc[h]<1)?go*net.w[IN*H+H+h]:0;a.g[IN*H+h]+=d[h];}
    a.g[NP-1]+=go;
    for(int i=0;i<p.n;i++){float*c=&a.g[p.ft[i]*H];for(int h=0;h<H;h++)c[h]+=d[h];}}
  a.t++;float lr=.001f*float(std::sqrt(1-std::pow(.999,a.t))/(1-std::pow(.9,a.t)));
  for(int i=0;i<NP;i++){float g=a.g[i];a.m[i]=.9f*a.m[i]+.1f*g;a.v[i]=.999f*a.v[i]+.001f*g*g;net.w[i]-=lr*a.m[i]/(std::sqrt(a.v[i])+1e-8f);}
  return float(L/bs);
}
static void train(const string&dir,double secs,vector<double>cps,int threads,int depth,double ratio,size_t window,bool adapt,bool resume){
  Net net;net.randomize(7);double t0=now(),off=0;long games=0,positions=0;
  if(resume){FILE*f=fopen((dir+"/state.txt").c_str(),"r");if(!f||fscanf(f,"%lf %ld %ld %lf",&off,&games,&positions,&ratio)!=4||!net.load(dir+"/latest.bin")){puts("nothing to resume");exit(1);}fclose(f);}
  else{net.save(dir+"/ckpt_00000000s.bin");FILE*f=fopen((dir+"/checkpoints.csv").c_str(),"w");fputs("file,seconds,games\nckpt_00000000s.bin,0,0\n",f);fclose(f);
    f=fopen((dir+"/train_log.csv").c_str(),"w");fputs("seconds,games,fresh_loss,replay_loss,ratio,decisive\n",f);fclose(f);
    f=fopen((dir+"/strength.csv").c_str(),"w");fputs("seconds,games,score_vs_previous,elo_gain,elo_total,ratio,plateau\n",f);fclose(f);}
  vector<Pos>buf;buf.reserve(window);size_t head=0;Adam adam;Rng r(std::random_device{}());
  Net prev=net;double elo=0,every=std::max(30.0,secs/12),nextArena=off+every,lastLog=0;size_t ci=0;
  while(ci<cps.size()&&cps[ci]<=off)ci++;
  int per=std::max(32,threads*8);long decisive=0,batchGames=0;
  while(off+now()-t0<secs){
    vector<Game>gs(per);std::atomic<int>next{0};vector<std::thread>th;U seed=r();
    for(int t=0;t<threads;t++)th.emplace_back([&,t]{Rng rr(seed+t*7919);for(int i;(i=next++)<per;)gs[i]=selfplay(net,rr,depth);});
    for(auto&t:th)t.join();
    vector<Pos>fresh;for(auto&g:gs){fresh.insert(fresh.end(),g.pos.begin(),g.pos.end());decisive+=g.result!=0;}
    games+=per;batchGames+=per;positions+=long(fresh.size());
    float fl=loss(net,fresh),rl=0;
    for(auto&p:fresh){if(buf.size()<window)buf.push_back(p);else{buf[head]=p;head=(head+1)%window;}}
    int steps=std::max(1,int(ratio*fresh.size()/256));for(int i=0;i<steps;i++)rl+=step(net,adam,buf,r,256);rl/=steps;
    double el=off+now()-t0;
    if(el-lastLog>=5){lastLog=el;FILE*f=fopen((dir+"/train_log.csv").c_str(),"a");
      fprintf(f,"%.1f,%ld,%.4f,%.4f,%.2f,%.3f\n",el,games,fl,rl,ratio,double(decisive)/batchGames);fclose(f);
      printf("%7.0fs  games %8ld  %6.1f/s  loss fresh %.3f replay %.3f  decisive %2.0f%%  ratio %.2f\n",el,games,games/el,fl,rl,100.0*decisive/batchGames,ratio);fflush(stdout);
      decisive=batchGames=0;
      net.save(dir+"/latest.bin");FILE*sf=fopen((dir+"/state.txt").c_str(),"w");fprintf(sf,"%f %ld %ld %f",el,games,positions,ratio);fclose(sf);
      net.save(dir+"/latest.bin");f=fopen((dir+"/state.txt").c_str(),"w");fprintf(f,"%f %ld %ld %f",el,games,positions,ratio);fclose(f);}
    while(ci<cps.size()&&el>=cps[ci]){char n[64];snprintf(n,64,"ckpt_%08ds.bin",int(cps[ci]));net.save(dir+"/"+n);
      FILE*f=fopen((dir+"/checkpoints.csv").c_str(),"a");fprintf(f,"%s,%.1f,%ld\n",n,el,games);fclose(f);printf("saved %s (%ld games)\n",n,games);ci++;}
    if(el>=nextArena){nextArena=el+every;
      double s=match(net,prev,100,depth,threads,unsigned(r())),c=std::clamp(s,.01,.99),gain=-400*std::log10(1/c-1);elo+=gain;
      bool plat=s<.54||(rl>0&&fl>rl*1.5&&s<.6);
      if(plat&&adapt)ratio=std::max(.5,ratio*.7); // less homework, more playing
      FILE*f=fopen((dir+"/strength.csv").c_str(),"a");fprintf(f,"%.1f,%ld,%.3f,%.0f,%.0f,%.2f,%d\n",el,games,s,gain,elo,ratio,int(plat));fclose(f);
      printf("arena: %.0f%% vs previous (%+.0f Elo)%s\n",s*100,gain,plat?"  [plateau]":"");
      prev=net;net.save(dir+"/latest.bin");
      f=fopen((dir+"/state.txt").c_str(),"w");fprintf(f,"%f %ld %ld %f",el,games,positions,ratio);fclose(f);}
  }
  double el=off+now()-t0;net.save(dir+"/latest.bin");FILE*f=fopen((dir+"/state.txt").c_str(),"w");fprintf(f,"%f %ld %ld %f",el,games,positions,ratio);fclose(f);
  for(;ci<cps.size()&&cps[ci]<=secs+1;ci++){char n[64];snprintf(n,64,"ckpt_%08ds.bin",int(cps[ci]));net.save(dir+"/"+n);f=fopen((dir+"/checkpoints.csv").c_str(),"a");fprintf(f,"%s,%.1f,%ld\n",n,el,games);fclose(f);}
  printf("done: %ld games in %.0fs (%.1f games/s)\n",games,el,games/el);
}
// ---------- minimal UCI so Stockfish matches and chess GUIs work ----------
static void uciLoop(const Net&net){
  Board b;b.set(START);auto s=std::make_unique<Search>();s->net=&net;vector<U>path;Rng r(std::random_device{}());string line;
  while(std::getline(std::cin,line)){std::istringstream in(line);string c;in>>c;
    if(c=="uci")std::cout<<"id name GOAT v1.0\nuciok"<<std::endl;
    else if(c=="isready")std::cout<<"readyok"<<std::endl;
    else if(c=="quit")break;
    else if(c=="position"){string t,fen;in>>t;path.clear();
      if(t=="fen"){string x;while(in>>x&&x!="moves")fen+=x+" ";b.set(fen);}else{b.set(START);in>>t;}
      string m;while(in>>m){if(m=="moves")continue;Moves L=b.legal();for(int i=0;i<L.n;i++)if(uci(L.m[i])==m){path.push_back(b.key);b.make(L.m[i]);break;}}}
    else if(c=="go"){int ms=100;string t;while(in>>t)if(t=="movetime")in>>ms;
      Moves L=b.legal();if(!L.n){std::cout<<"bestmove 0000"<<std::endl;continue;}
      Move best=L.m[0];bool have_prev=false;double end=now()+ms*.001*.9;s->stop=false;
      for(int d=1;d<=30;d++){
        // Order root moves by capture/history (and previous best) for pruning.
        float ord[256];
        for(int i=0;i<L.n;i++){int mv=L.m[i];ord[i]=float(s->hist[b.stm][mv&4095])+(b.sq[(mv>>6)&63]>=0?1<<28:0);if(have_prev&&mv==best)ord[i]+=2e9f;}
        for(int i=0;i<L.n;i++){int j=i;for(int k=i+1;k<L.n;k++)if(ord[k]>ord[j])j=k;if(j!=i){std::swap(ord[i],ord[j]);std::swap(L.m[i],L.m[j]);}}
        s->path=path;s->deadline=d>1?end:0;
        int bi=0;float bv=-3;s->root_ab(b,L,d,bi,bv);
        if(s->stop)break;
        best=L.m[bi];have_prev=true;
        if(bv>1.5f||now()>end)break;
      }
      std::cout<<"bestmove "<<uci(best)<<std::endl;}
  }
}
int main(int argc,char**argv){
  init();vector<string>a(argv+1,argv+argc);if(a.empty()){puts("modes: perft | train | match | uci");return 1;}
  auto opt=[&](const string&k,const string&d){for(size_t i=1;i+1<a.size();i++)if(a[i]==k)return a[i+1];return d;};
  int threads=std::stoi(opt("--threads",std::to_string(std::max(1u,std::thread::hardware_concurrency()))));
  if(a[0]=="perft"){Board b;b.set(opt("--fen",START));double t=now();U n=perft(b,std::stoi(opt("--depth","5")));printf("%llu nodes %.2fs\n",(unsigned long long)n,now()-t);}
  else if(a[0]=="train"){vector<double>cps;std::istringstream in(opt("--cps","150,600,3600,14400"));string x;while(std::getline(in,x,','))cps.push_back(std::stod(x));
    bool res=false;for(auto&s:a)res|=s=="--resume";
    train(opt("--dir","runs"),std::stod(opt("--seconds","14400")),cps,threads,std::stoi(opt("--depth","1")),std::stod(opt("--ratio","2")),std::stoull(opt("--window","1500000")),opt("--adapt","1")=="1",res);}
  else if(a[0]=="match"){Net x,y;if(!x.load(a.at(1))||!y.load(a.at(2))){puts("cannot load nets");return 1;}
    printf("%.4f\n",match(x,y,std::stoi(opt("--games","200")),std::stoi(opt("--depth","1")),threads,123));}
  else if(a[0]=="uci"){Net n;if(!n.load(a.at(1))){puts("cannot load net");return 1;}uciLoop(n);}
}
