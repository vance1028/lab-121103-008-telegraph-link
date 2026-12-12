// bench.cpp — 客运联调短缆脉冲反射与采样位更换：离线时域数值复核工具 (C++17)
//
// 流程：
//  0. 参考线收敛（均匀周期有损线，三档网格）
//  1. 候选相容性：6 个负载/接头候选 × 2 个模块时间常数 vs 端口截幅读数与隔离采样来件
//  2. 补测可辨识性：支线末端 / 接头后侧 两案的可辨识窗口与不可确认候选
//  3. 方案评估：登记延发(2.50) / 登记换载(1.9->1.25, 2.15) 的各帧可用采样时段
//  4. 追加第三脉冲(3.10/3.30) 的取帧窗口（两案分别可试发）
//  5. 时钟核对：switch-witness 各修订版的仿射时钟与 frame-trace 拟合，确认候选
//  6. 终端仲裁：terminal-actions 事件流处理（同一终端一帧一处、先到优先、逾签截止失效）
//  7. 登记：已签认窗口保留、未发登记可解除、下一轮两案登记
//  8. 能量账：4096 总空间单元、6 候选、两次发波组合，残差 <0.5%
#include "netsim.hpp"
#include <array>
#include <atomic>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <sys/resource.h>

using namespace bench;

namespace {

// ---------------- 小工具 ----------------
std::vector<std::string> splitCsv(const std::string& line) {
  std::vector<std::string> out; std::string f; std::istringstream ss(line);
  while (std::getline(ss, f, ',')) out.push_back(f);
  return out;
}
std::vector<std::map<std::string, std::string>> loadTable(const std::string& path) {
  std::ifstream in(path);
  if (!in) { std::cerr << "missing " << path << "\n"; std::exit(2); }
  std::string line; std::getline(in, line);
  const auto head = splitCsv(line);
  std::vector<std::map<std::string, std::string>> rows;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    const auto f = splitCsv(line);
    std::map<std::string, std::string> m;
    for (size_t i = 0; i < head.size() && i < f.size(); ++i) m[head[i]] = f[i];
    rows.push_back(std::move(m));
  }
  return rows;
}
double D(const std::map<std::string, std::string>& m, const std::string& k) { return std::stod(m.at(k)); }
long L(const std::map<std::string, std::string>& m, const std::string& k) { return std::stol(m.at(k)); }

template <typename F> void parallel2(size_t n, F&& f) { // 两核
  if (n == 0) return;
  std::atomic<size_t> next{0};
  auto w = [&]() { for (;;) { size_t i = next.fetch_add(1); if (i >= n) break; f(i); } };
  std::thread t(w); w(); t.join();
}

// ---------------- 序列统计 ----------------
int idxLo(const Series& s, double a) { return std::max(0, (int)std::ceil(a / s.dt - 1e-9)); }
int idxHi(const Series& s, double b) { return std::min((int)s.y.size() - 1, (int)std::floor(b / s.dt + 1e-9)); }
double peakPos(const Series& s, double a, double b) {
  double m = -1e30; for (int i = idxLo(s, a); i <= idxHi(s, b); ++i) m = std::max(m, s.y[i]); return m;
}
double peakNeg(const Series& s, double a, double b) {
  double m = 1e30; for (int i = idxLo(s, a); i <= idxHi(s, b); ++i) m = std::min(m, s.y[i]); return m;
}
double peakAbs(const Series& s, double a, double b) {
  double m = 0; for (int i = idxLo(s, a); i <= idxHi(s, b); ++i) m = std::max(m, std::fabs(s.y[i])); return m;
}
Series addS(const Series& a, const Series& b) {
  Series s; s.dt = a.dt; s.y.resize(a.y.size());
  for (size_t i = 0; i < a.y.size(); ++i) s.y[i] = a.y[i] + b.y[i];
  return s;
}
Series zeroLike(const Series& a) { Series s; s.dt = a.dt; s.y.assign(a.y.size(), 0.0); return s; }
std::string pass(bool ok) { return ok ? "合格" : "不合格"; }

// 隔直模块：du/dt=(V-u)/tau, u(0)=0, 读数 = V-u；量程切换不重新充电
Series moduleFilter(const Series& cable, double tau) {
  Series out; out.dt = cable.dt; out.y.resize(cable.y.size());
  double u = 0.0; const double a = std::exp(-cable.dt / tau);
  out.y[0] = cable.y[0];
  for (size_t i = 1; i < cable.y.size(); ++i) {
    u = u * a + (1 - a) * 0.5 * (cable.y[i - 1] + cable.y[i]);
    out.y[i] = cable.y[i] - u;
  }
  return out;
}

struct Run { double a, b; };
std::vector<Run> okRuns(const Series& s, const std::vector<char>& ok, double minLen) {
  std::vector<Run> out; int n = (int)ok.size(), i = 0;
  while (i < n) {
    if (!ok[i]) { ++i; continue; }
    int j = i; while (j < n && ok[j]) ++j;
    const double a = i * s.dt, b = (j - 1) * s.dt;
    if (b - a >= minLen - 1e-12) out.push_back({a, b});
    i = j;
  }
  return out;
}
std::string runStr(const std::vector<Run>& rs) {
  if (rs.empty()) return "无";
  std::ostringstream o;
  for (size_t k = 0; k < rs.size(); ++k) {
    if (k) o << " ";
    o << "[" << std::fixed << std::setprecision(3) << rs[k].a << "," << rs[k].b << "]"
      << "(" << std::setprecision(3) << rs[k].b - rs[k].a << ")";
  }
  return o.str();
}

// ---------------- 候选与方案 ----------------
struct Cand { double z, r; };
const std::array<Cand, 6> kCands = {{{0.45, 0.05}, {0.45, 0.15}, {0.8, 0.05}, {0.8, 0.15}, {1.4, 0.05}, {1.4, 0.15}}};
std::string candStr(const Cand& c) {
  std::ostringstream o; o << "Z=" << c.z << " r=" << c.r; return o.str();
}
enum Scheme { kDelay = 0, kChange = 1 };
NetParams schemeNet(const Cand& c, int sch) {
  if (sch == kDelay) return {c.r, c.z, c.z, 1e30};       // 延发：原负载，二发 2.50
  return {c.r, c.z, 1.25, 1.9};                          // 换载：1.9 改 1.25，二发 2.15
}
double schemeT2(int sch) { return sch == kDelay ? 2.50 : 2.15; }
const char* schemeName(int sch) { return sch == kDelay ? "延发(二发2.50,原负载)" : "换载(t=1.9->1.25,二发2.15)"; }

// 脉冲序号：0=P1(t=0) 1=P2 2=P3a(3.10) 3=P3b(3.30)
struct CandRuns {
  RunOut orig;                 // 原始配置单发 P1（相容性/补测用）
  RunOut sch[2][4];            // 两方案 × 各脉冲单独传播（同一真实变更时序）
  RunOut naiveOld, naiveNew;   // 叠表对照：旧负载全程 P1 + 新负载全程 P2
};

// ---------------- 帧评估 ----------------
struct FrameEval {
  double newPeak = 0, residMax = 0, totalMax = 0, modPeak = 0, modBase = 0;
  std::vector<Run> usable;
};
// 主端（main-wide 直连 ±0.45）：新帧贡献峰、残留、总量程
FrameEval evalMain(const Series& nw, const Series& resid, const Series& total,
                   double a, double b, double peakThr) {
  FrameEval r;
  r.newPeak = peakPos(nw, a, b); r.residMax = peakAbs(resid, a, b); r.totalMax = peakAbs(total, a, b);
  std::vector<char> ok(nw.y.size(), 0);
  for (int i = idxLo(nw, a); i <= idxHi(nw, b); ++i)
    ok[i] = (std::fabs(resid.y[i]) <= 0.05) && (std::fabs(total.y[i]) <= 0.45);
  for (const Run& w : okRuns(nw, ok, 0.05))
    if (peakPos(nw, w.a, w.b) >= peakThr) r.usable.push_back(w);
  return r;
}
// 支端（隔直模块，量程 ±0.08/±0.23）：缆端合格 + 模块基线 ±0.04（无新脉冲贡献时）
FrameEval evalBranch(const Series& nwC, const Series& residC, const Series& modTotal,
                     double rangeLim, double a, double b) {
  FrameEval r;
  r.newPeak = peakPos(nwC, a, b); r.residMax = peakAbs(residC, a, b);
  r.modPeak = peakPos(modTotal, a, b);
  std::vector<char> ok(nwC.y.size(), 0);
  for (int i = idxLo(nwC, a); i <= idxHi(nwC, b); ++i) {
    const bool base = std::fabs(nwC.y[i]) <= 1e-3; // 无新脉冲贡献
    ok[i] = (std::fabs(residC.y[i]) <= 0.05) && (std::fabs(modTotal.y[i]) <= rangeLim)
            && (!base || std::fabs(modTotal.y[i]) <= 0.04);
  }
  for (const Run& w : okRuns(nwC, ok, 0.05))
    if (peakPos(nwC, w.a, w.b) > 0.20) r.usable.push_back(w);
  // 基线：新脉冲到达前的模块读数
  r.modBase = peakAbs(modTotal, a, std::min(b, a + 0.20));
  return r;
}

// ---------------- 仿射时钟 ----------------
struct AffineClock {
  long t1 = 0, t2 = 1; double lo1 = 0, hi1 = 0, lo2 = 1, hi2 = 2;
  std::pair<double, double> map(long tick) const {
    const double f = double(tick - t1) / double(t2 - t1);
    return {lo1 + f * (lo2 - lo1), hi1 + f * (hi2 - hi1)};
  }
};

std::string fmt(double v, int p = 4) {
  std::ostringstream o; o << std::fixed << std::setprecision(p) << v; return o.str();
}

} // namespace

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : "samples";
  const auto inputsN = loadTable(dir + "/inputs-normal.csv");
  const auto inputsB = loadTable(dir + "/inputs-boundary.csv");
  const auto probes = loadTable(dir + "/isolated-probes.csv");
  const auto witness = loadTable(dir + "/switch-witness.csv");
  const auto actions = loadTable(dir + "/terminal-actions.csv");
  const auto traceCsv = loadTable(dir + "/frame-trace.csv");
  const auto refN = loadTable(dir + "/reference-normal.csv");
  const auto refB = loadTable(dir + "/reference-boundary.csv");

  std::cout << std::fixed;
  std::cout << "==== 离线时域数值复核：两段同轴+分支演示回路（合成低压参数） ====\n\n";

  // ---------- 0. 参考线收敛 ----------
  std::cout << "== [0] 均匀周期有损线参考复核（解析解 a e^{-dt} sin(2π(x-t))） ==\n";
  for (const auto* ref : {&refN, &refB}) {
    const double a = D(ref->front(), "a"), d = D(ref->front(), "d"), t = D(ref->front(), "t");
    std::vector<std::pair<double, double>> pts;
    for (const auto& row : *ref) pts.push_back({D(row, "x"), D(row, "reference")});
    std::cout << "  a=" << a << " d=" << d << " t=" << t << ":\n";
    double prev = 0;
    for (int M : {1024, 2048, 4096}) {
      double rms, mx; runReference(M, a, d, t, pts, rms, mx);
      std::cout << "    网格=" << M << "  RMS=" << std::scientific << std::setprecision(3) << rms
                << "  max=" << mx << std::fixed;
      if (prev > 0) std::cout << "  收敛比=" << std::setprecision(2) << prev / rms;
      std::cout << (rms <= 0.01 ? "  [合格<=0.01]" : "  [超差!]") << "\n";
      prev = rms;
    }
  }

  // ---------- 物理计算（两核并行） ----------
  std::array<CandRuns, 6> cr;
  {
    std::vector<std::pair<int, std::function<void()>>> tasks;
    for (int c = 0; c < 6; ++c) {
      tasks.push_back({c, [&, c] { // 原始配置单发（相容性）
        cr[c].orig = runNet({kCands[c].r, kCands[c].z, kCands[c].z, 1e30}, {0.0}, makeGrid(4096), 2.0, true, false);
      }});
      for (int s = 0; s < 2; ++s)
        for (int p = 0; p < 4; ++p)
          tasks.push_back({c, [&, c, s, p] { // 方案 × 脉冲单独传播
            static const double sends[4] = {0.0, schemeT2(s), 3.10, 3.30};
            double t0 = sends[p]; if (p == 1) t0 = schemeT2(s);
            cr[c].sch[s][p] = runNet(schemeNet(kCands[c], s), {t0}, makeGrid(2048), 5.0, true, false);
          }});
      tasks.push_back({c, [&, c] { // 叠表对照
        cr[c].naiveOld = runNet({kCands[c].r, kCands[c].z, kCands[c].z, 1e30}, {0.0}, makeGrid(2048), 5.0, true, false);
        cr[c].naiveNew = runNet({kCands[c].r, 1.25, 1.25, 1e30}, {2.15}, makeGrid(2048), 5.0, true, false);
      }});
    }
    std::vector<std::function<void()>> fns;
    for (auto& t : tasks) fns.push_back(t.second);
    parallel2(fns.size(), [&](size_t i) { fns[i](); });
  }

  // ---------- 8. 能量账（4096 单元 × 6 候选 × 两次发波） ----------
  std::cout << "\n== [8] 能量账（4096 总空间单元，6 候选，两次发波组合） ==\n";
  double worstRes = 0;
  for (int s = 0; s < 2; ++s) {
    std::cout << "  " << schemeName(s) << ":\n";
    std::array<EnergyOut, 6> eo;
    parallel2(6, [&](size_t c) {
      eo[c] = runNet(schemeNet(kCands[c], s), {0.0, schemeT2(s)}, makeGrid(4096), 5.0, false, true).e;
    });
    for (int c = 0; c < 6; ++c) {
      worstRes = std::max(worstRes, eo[c].residual);
      std::cout << "    " << candStr(kCands[c]) << "  输入=" << fmt(eo[c].ein)
                << " 耗散=" << fmt(eo[c].ediss) << " 末储能=" << fmt(eo[c].estore)
                << " 残差=" << std::scientific << std::setprecision(2) << eo[c].residual << std::fixed
                << (eo[c].residual < 0.005 ? " [合格<0.5%]" : " [超差!]") << "\n";
    }
  }
  std::cout << "  最大残差=" << std::scientific << std::setprecision(3) << worstRes << std::fixed
            << (worstRes < 0.005 ? "  [能量账合格]" : "  [能量账超差!]") << "\n";

  // ---------- 场景 ----------
  const struct Scn { const char* name; const std::vector<std::map<std::string, std::string>>* inputs; } scns[2] = {
    {"normal", &inputsN}, {"boundary", &inputsB}};
  for (int sc = 0; sc < 2; ++sc) {
    const std::string scn = scns[sc].name;
    std::cout << "\n========== 场景 " << scn << " ==========\n";

    // ---- 1. 候选相容性 ----
    std::cout << "-- [1] 候选相容性（端口截幅读数 + 隔离采样来件） --\n";
    const auto& inRows = *scns[sc].inputs;
    for (const auto& row : inRows)
      std::cout << "  来件 " << row.at("kind") << " " << row.at("port") << " [" << row.at("t_start")
                << "," << row.at("t_end") << "] [" << row.at("lower") << "," << row.at("upper")
                << "] " << row.at("qualifier") << " " << row.at("configuration") << "\n";
    std::vector<const std::map<std::string, std::string>*> scProbes;
    for (const auto& p : probes) if (p.at("scenario") == scn) scProbes.push_back(&p);
    std::array<bool, 6> consistent{}; std::array<std::string, 6> tauOk;
    const auto* fv = &inRows.front(); // first_voltage 行
    for (int c = 0; c < 6; ++c) {
      const Series& vb = cr[c].orig.p.vBr;
      const double cablePk = peakPos(vb, D(*fv, "t_start"), D(*fv, "t_end"));
      const double lo = D(*fv, "lower"), hi = D(*fv, "upper");
      bool okCable;
      if (fv->at("qualifier") == "clipped") okCable = cablePk >= lo - 1e-9; // 截幅：下界可信
      else if (fv->at("qualifier") == "uncalibrated") okCable = true;        // 占位观测不作依据
      else okCable = cablePk >= lo - 1e-9 && cablePk <= hi + 1e-9;
      std::string taus;
      for (double tau : {0.10, 0.25}) {
        Series y = moduleFilter(vb, tau);
        bool ok = true;
        for (const auto* pr : scProbes) {
          const double plo = D(*pr, "lower"), phi = D(*pr, "upper");
          const std::string& q = pr->at("qualifier");
          if (q == "uncalibrated") continue;
          const double ext = pr->at("extremum") == "positive"
              ? peakPos(y, D(*pr, "start"), D(*pr, "end"))
              : peakNeg(y, D(*pr, "start"), D(*pr, "end"));
          bool one;
          if (q == "clipped") one = ext >= plo - 1e-9;            // 正向截幅：下界可信
          else if (q == "clipped_negative") one = ext <= phi + 1e-9; // 负向截幅：上界可信
          else one = ext >= plo - 1e-9 && ext <= phi + 1e-9;
          ok = ok && one;
        }
        if (ok) taus += (taus.empty() ? "" : ",") + fmt(tau, 2);
      }
      consistent[c] = okCable && !taus.empty();
      tauOk[c] = taus;
      std::cout << "  " << candStr(kCands[c]) << ": 缆端峰=" << fmt(cablePk)
                << (okCable ? " 在读数内" : " 与读数不符") << "；模块 tau 相容={" << (taus.empty() ? "无" : taus)
                << "} => " << (consistent[c] ? "相容" : "排除") << "\n";
    }
    int nCons = 0; for (bool b : consistent) nCons += b;
    std::cout << "  相容候选 " << nCons << "/6；" << (nCons == 6 ? "均相容" : "非均相容（已有候选被端口读数排除）") << "\n";

    // ---- 2. 补测可辨识性 ----
    std::cout << "-- [2] 补测可辨识性（中继端=接头后侧 / 负载端=支线末端，读数容差 0.004） --\n";
    const double tol = 0.004;
    struct ProbeOpt { const char* name; const Series* (CandRuns::*get); double a, b; double range; };
    for (int opt = 0; opt < 2; ++opt) {
      const double a = opt == 0 ? 1.40 : 1.65, b = opt == 0 ? 1.56 : 1.85;
      std::cout << "  案" << (opt == 0 ? "A 支线末端" : "B 接头后侧") << " [" << fmt(a, 2) << "," << fmt(b, 2) << "]:\n";
      std::array<double, 6> pred;
      for (int c = 0; c < 6; ++c) {
        const Series& s = opt == 0 ? cr[c].orig.p.vBr : cr[c].orig.p.vT;
        pred[c] = peakPos(s, a, b);
        const char* sat = pred[c] > 0.23 ? "（超二档±0.23，截幅仅得下界）"
                        : pred[c] > 0.08 ? "（需二档±0.23）" : "（一档±0.08 可测）";
        std::cout << "    " << candStr(kCands[c]) << " 预计峰=" << fmt(pred[c]) << sat
                  << (consistent[c] ? " [相容候选]" : "") << "\n";
      }
      // 在相容候选内判定可区分性（考虑饱和：>0.23 只能给下界）
      std::string unconf;
      for (int c = 0; c < 6; ++c) {
        if (!consistent[c]) continue;
        for (int d = c + 1; d < 6; ++d) {
          if (!consistent[d]) continue;
          const bool sat = pred[c] > 0.23 || pred[d] > 0.23;
          if (sat || std::fabs(pred[c] - pred[d]) <= tol) {
            unconf += "    不可区分: " + candStr(kCands[c]) + " vs " + candStr(kCands[d]);
            unconf += sat ? "（截幅）\n" : "（差值" + fmt(std::fabs(pred[c] - pred[d])) + "<=容差）\n";
          }
        }
      }
      std::cout << (unconf.empty() ? "    相容候选均可由此窗区分确认\n" : unconf);
    }

    // ---- 3. 方案评估 ----
    std::cout << "-- [3] 方案评估（保留旧终端确认窗主[1.25,1.56]/[3.40,4.03]，支[3.45,4.12]） --\n";
    for (int c = 0; c < 6; ++c) {
      if (!consistent[c]) continue;
      std::cout << "  候选 " << candStr(kCands[c]) << ":\n";
      for (int s = 0; s < 2; ++s) {
        const RunOut& p1 = cr[c].sch[s][0]; const RunOut& p2 = cr[c].sch[s][1];
        Series tot12m = addS(p1.p.vMain, p2.p.vMain), tot12b = addS(p1.p.vBr, p2.p.vBr);
        Series zero = zeroLike(p1.p.vMain);
        FrameEval f1 = evalMain(p1.p.vMain, zero, p1.p.vMain, 1.25, 1.56, 0.055); // 窗内无它脉冲
        FrameEval f2m = evalMain(p2.p.vMain, p1.p.vMain, tot12m, 3.40, 4.03, 0.055);
        FrameEval f2b = evalBranch(p2.p.vBr, p1.p.vBr, moduleFilter(tot12b, 0.10), 0.23, 3.45, 4.12);
        std::cout << "    " << schemeName(s) << ":\n";
        std::cout << "      帧1 主[1.25,1.56]: 独立峰=" << fmt(f1.newPeak) << "(" << pass(f1.newPeak >= 0.055)
                  << ">=0.055) 总峰=" << fmt(f1.totalMax) << "(" << pass(f1.totalMax <= 0.45)
                  << "<=0.45) 可用=" << runStr(f1.usable) << "\n";
        std::cout << "      帧2 主[3.40,4.03]: 新峰=" << fmt(f2m.newPeak) << " 残留=" << fmt(f2m.residMax)
                  << "(" << pass(f2m.residMax <= 0.05) << "<=0.05) 可用=" << runStr(f2m.usable) << "\n";
        std::cout << "      帧2 支[3.45,4.12]: 新峰=" << fmt(f2b.newPeak) << "(" << pass(f2b.newPeak > 0.20)
                  << ">0.20) 残留=" << fmt(f2b.residMax) << " 可用=" << runStr(f2b.usable) << "\n";
        const bool mainOk = !f2m.usable.empty(), brOk = !f2b.usable.empty();
        std::cout << "      下一帧可靠端口: ";
        if (mainOk && brOk) std::cout << "主端、支端均可";
        else if (mainOk) std::cout << "仅主端";
        else if (brOk) std::cout << "仅支端";
        else std::cout << "均不可";
        if (mainOk && !brOk)
          std::cout << "；第二次发波标记只能在主端确认、支端不可辨识 => 后续取读必须转到主端，且不得占用已登记主端确认窗";
        std::cout << "\n";
        // 叠表误差（换载方案）
        if (s == kChange) {
          Series naive = addS(cr[c].naiveOld.p.vBr, cr[c].naiveNew.p.vBr);
          Series tru = addS(p1.p.vBr, p2.p.vBr);
          double mx = 0, tmx = 0;
          for (size_t i = 0; i < tru.y.size(); ++i) {
            const double d = std::fabs(naive.y[i] - tru.y[i]);
            if (d > mx) { mx = d; tmx = i * tru.dt; }
          }
          std::cout << "      叠表误差(支端): max|新旧单次叠加-真实切换|=" << fmt(mx)
                    << " @t=" << fmt(tmx, 3) << "（禁止以叠表替代切换当时真实状态）\n";
        }
        // 端口电压/电流极值（两发全历程合成）
        {
          const RunOut& q3 = cr[c].sch[s][2];
          auto ext = [&](const Series& v, const char* nm) {
            double vp = -1e30, vn = 1e30; int ip = 0, in = 0;
            for (size_t i = 0; i < v.y.size(); ++i) {
              if (v.y[i] > vp) { vp = v.y[i]; ip = (int)i; }
              if (v.y[i] < vn) { vn = v.y[i]; in = (int)i; }
            }
            std::cout << "        " << nm << " V+=" << fmt(vp) << "@" << fmt(ip * v.dt, 2)
                      << " V-=" << fmt(vn) << "@" << fmt(in * v.dt, 2);
          };
          std::cout << "      端口极值（V/I，两发+追加合成全程）:\n";
          Series v;
          v = addS(addS(p1.p.vSrc, p2.p.vSrc), q3.p.vSrc); ext(v, "源端  "); Series i1 = addS(addS(p1.p.iSrc, p2.p.iSrc), q3.p.iSrc); ext(i1, " I"); std::cout << "\n";
          v = addS(addS(p1.p.vJA, p2.p.vJA), q3.p.vJA);   ext(v, "接头后"); std::cout << "\n";
          v = addS(addS(p1.p.vT, p2.p.vT), q3.p.vT);       ext(v, "分支点"); std::cout << "\n";
          v = addS(addS(p1.p.vMain, p2.p.vMain), q3.p.vMain); ext(v, "主端  "); Series i2 = addS(addS(p1.p.iMain, p2.p.iMain), q3.p.iMain); ext(i2, " I"); std::cout << "\n";
          v = addS(addS(p1.p.vBr, p2.p.vBr), q3.p.vBr);     ext(v, "支端  "); Series i3 = addS(addS(p1.p.iBr, p2.p.iBr), q3.p.iBr); ext(i3, " I"); std::cout << "\n";
        }
      }
    }

    // ---- 4. 追加第三脉冲 ----
    std::cout << "-- [4] 追加第三脉冲取帧窗 [4.30,4.95]（主>=0.055 / 支>0.20，残留<=0.05，连续0.05） --\n";
    for (int c = 0; c < 6; ++c) {
      if (!consistent[c]) continue;
      for (int s = 0; s < 2; ++s) {
        for (int p3 = 2; p3 <= 3; ++p3) {
          const RunOut& p1 = cr[c].sch[s][0]; const RunOut& p2 = cr[c].sch[s][1]; const RunOut& q = cr[c].sch[s][p3];
          Series rm = addS(p1.p.vMain, p2.p.vMain), rb = addS(p1.p.vBr, p2.p.vBr);
          Series totm = addS(rm, q.p.vMain), totb = addS(rb, q.p.vBr);
          FrameEval fm = evalMain(q.p.vMain, rm, totm, 4.30, 4.95, 0.055);
          FrameEval fb = evalBranch(q.p.vBr, rb, moduleFilter(totb, 0.10), 0.23, 4.30, 4.95);
          std::cout << "  " << candStr(kCands[c]) << " " << (s == kDelay ? "延发" : "换载")
                    << " 三发t=" << (p3 == 2 ? "3.10" : "3.30") << ": 主新峰=" << fmt(fm.newPeak)
                    << " 主残留=" << fmt(fm.residMax) << " 主可用=" << runStr(fm.usable)
                    << " | 支新峰=" << fmt(fb.newPeak) << " 支残留=" << fmt(fb.residMax)
                    << " 支可用=" << runStr(fb.usable) << " 模块基线=" << fmt(fb.modBase)
                    << " 模块峰=" << fmt(fb.modPeak) << "\n";
        }
      }
    }
    if (sc == 1)
      std::cout << "  注：boundary 的 SS1 规定本次对照第三帧只能在校准后的 3.10 附近发出；"
                   "3.30 仅属另一次未预留首项的训练来件。\n";
    std::cout << "  窗[4.30,4.95]与已登记主窗[1.25,1.56]/[3.40,4.03]不重叠，未占用已登记主窗。\n";

    // ---- 5. 时钟核对与 frame-trace 拟合 ----
    std::cout << "-- [5] switch-witness 时钟核对与 frame-trace 拟合 --\n";
    std::vector<const std::map<std::string, std::string>*> scWit, scTrace;
    for (const auto& w : witness) if (w.at("scenario") == scn) scWit.push_back(&w);
    for (const auto& t : traceCsv) if (t.at("scenario") == scn) scTrace.push_back(&t);
    const std::string traceCfg = scTrace.empty() ? "" : scTrace.front()->at("configuration");
    const int fitScheme = traceCfg == "changed_early" ? kChange : kDelay;
    // 每个修订版：用最优(候选,tau,三发)拟合残差判定时钟可用性
    struct ClockFit { int rev; double arrival; AffineClock clk; double resid; long stable; int newRange; };
    std::vector<ClockFit> fits;
    for (const auto* w : scWit) {
      if (w->at("channel") != "range") continue;
      ClockFit cf; cf.rev = (int)L(*w, "revision"); cf.arrival = D(*w, "arrival");
      cf.stable = L(*w, "stable_tick"); cf.newRange = (int)L(*w, "new_range");
      cf.clk.t1 = L(*w, "anchor1_tick"); cf.clk.lo1 = D(*w, "anchor1_lo"); cf.clk.hi1 = D(*w, "anchor1_hi");
      cf.clk.t2 = L(*w, "anchor2_tick"); cf.clk.lo2 = D(*w, "anchor2_lo"); cf.clk.hi2 = D(*w, "anchor2_hi");
      cf.resid = 1e30; fits.push_back(cf);
    }
    std::array<double, 6> bestResid, bestTau; std::array<int, 6> bestT3;
    bestResid.fill(1e30); bestTau.fill(0); bestT3.fill(0);
    for (auto& cf : fits) {
      for (int c = 0; c < 6; ++c) {
        if (!consistent[c]) { bestResid[c] = 1e30; continue; }
        for (double tau : {0.10, 0.25}) {
          for (int p3 = 2; p3 <= 3; ++p3) {
            Series tot = addS(addS(cr[c].sch[fitScheme][0].p.vBr, cr[c].sch[fitScheme][1].p.vBr),
                              cr[c].sch[fitScheme][p3].p.vBr);
            Series y = moduleFilter(tot, tau);
            double worst = 0;
            for (const auto* tr : scTrace) {
              const auto iv = cf.clk.map(L(*tr, "local_tick"));
              const double tm = 0.5 * (iv.first + iv.second);
              if (tm < 0 || tm > 5.0) continue;
              const double v = y.y[std::min((int)y.y.size() - 1, std::max(0, (int)std::llround(tm / y.dt)))];
              const double lo = D(*tr, "lower"), hi = D(*tr, "upper");
              double d = 0;
              if (v < lo) d = lo - v; else if (v > hi) d = v - hi;
              worst = std::max(worst, d);
            }
            if (worst < bestResid[c]) { bestResid[c] = worst; bestTau[c] = tau; bestT3[c] = p3; }
            if (worst < cf.resid) cf.resid = worst;
          }
        }
      }
      std::cout << "  量程盒 " << "rev" << cf.rev << "（到达 " << fmt(cf.arrival, 2)
                << "）: stable_tick=" << cf.stable << " 最优拟合残差=" << fmt(cf.resid)
                << (cf.resid <= 0.004 ? " [时钟可采用]" : " [拒收：与轨迹不符]") << "\n";
    }
    // 选定时钟：残差合格的最新 revision
    const ClockFit* clk = nullptr;
    for (const auto& cf : fits) if (cf.resid <= 0.004 && (!clk || cf.rev >= clk->rev)) clk = &cf;
    if (!clk && !fits.empty()) clk = &fits.back();
    int confCand = -1; double confTau = 0;
    if (clk) {
      const auto st = clk->clk.map(clk->stable);
      std::cout << "  采用时钟：rev" << clk->rev << "（单设备所有边界同一仿射时钟）；stable_tick "
                << clk->stable << " -> t∈[" << fmt(st.first, 3) << "," << fmt(st.second, 3)
                << "]（含换挡盲区 0.015）\n";
      double best = 1e30;
      for (int c = 0; c < 6; ++c)
        if (consistent[c] && bestResid[c] < best) { best = bestResid[c]; confCand = c; confTau = bestTau[c]; }
      if (confCand >= 0 && best <= 0.004) {
        std::cout << "  frame-trace 确认: " << candStr(kCands[confCand]) << " tau=" << fmt(confTau, 2)
                  << " 三发t=" << (bestT3[confCand] == 2 ? "3.10" : "3.30") << "（残差 " << fmt(best) << "）\n";
      } else {
        std::cout << "  frame-trace 无法确认任何相容候选（最优残差 " << fmt(best) << "）\n";
        confCand = -1;
      }
      for (int c = 0; c < 6; ++c)
        if (consistent[c] && c != confCand)
          std::cout << "  被轨迹排除: " << candStr(kCands[c]) << "（残差 " << fmt(bestResid[c]) << "）\n";
    }
    // 轨迹行档位与量程核对
    if (clk && !scTrace.empty()) {
      bool rangeOk = true, clipOk = true, gapOk = true;
      double prevT = -1;
      for (const auto* tr : scTrace) {
        const long tick = L(*tr, "local_tick");
        const int rg = (int)L(*tr, "range");
        const int expect = tick >= clk->stable ? clk->newRange : 1;
        if (rg != expect) rangeOk = false;
        const double lim = rg == 1 ? 0.08 : 0.23;
        if (std::fabs(D(*tr, "lower")) > lim + 1e-9 || std::fabs(D(*tr, "upper")) > lim + 1e-9) clipOk = false;
        const auto iv = clk->clk.map(tick);
        const double tm = 0.5 * (iv.first + iv.second);
        if (prevT >= 0 && tm - prevT >= 0.008) gapOk = false;
        prevT = tm;
      }
      std::cout << "  轨迹档位与 witness 一致: " << (rangeOk ? "是" : "否")
                << "；读数未削顶: " << (clipOk ? "是" : "否（存在过载标记，相应段不可补做）")
                << "；相邻 tick 时差<0.008 连贯: " << (gapOk ? "是" : "否") << "\n";
    }

    // ---- 6. 终端仲裁 ----
    std::cout << "-- [6] 终端仲裁（同一终端一帧一处；先到优先；待更正如期未签则失效） --\n";
    // 帧3 物理结论（用确认候选；无确认则用首相容候选并标注）
    int useCand = confCand >= 0 ? confCand : -1;
    if (useCand < 0) for (int c = 0; c < 6; ++c) if (consistent[c]) { useCand = c; break; }
    const double useTau = confCand >= 0 ? confTau : 0.10;
    if (confCand < 0) std::cout << "  注意：无轨迹确认候选，帧3 物理按首相容候选 " << candStr(kCands[useCand]) << " 预估\n";
    // 帧3 评价函数（指定窗口）
    auto branchF3 = [&](double a, double b) {
      const RunOut& p1 = cr[useCand].sch[fitScheme][0]; const RunOut& p2 = cr[useCand].sch[fitScheme][1];
      const RunOut& q = cr[useCand].sch[fitScheme][2];
      Series rb = addS(p1.p.vBr, p2.p.vBr);
      return evalBranch(q.p.vBr, rb, moduleFilter(addS(rb, q.p.vBr), useTau), 0.23, a, b);
    };
    auto mainF3 = [&](double a, double b) {
      const RunOut& p1 = cr[useCand].sch[fitScheme][0]; const RunOut& p2 = cr[useCand].sch[fitScheme][1];
      const RunOut& q = cr[useCand].sch[fitScheme][2];
      Series rm = addS(p1.p.vMain, p2.p.vMain);
      return evalMain(q.p.vMain, rm, addS(rm, q.p.vMain), a, b, 0.055);
    };
    // 事件流（actions + witness 到达）
    struct Ev { double t; int kind; const std::map<std::string, std::string>* row; };
    std::vector<Ev> evs;
    for (const auto& a : actions) if (a.at("scenario") == scn) evs.push_back({D(a, "arrival"), 0, &a});
    for (const auto* w : scWit) evs.push_back({D(*w, "arrival"), 1, w});
    std::sort(evs.begin(), evs.end(), [](const Ev& x, const Ev& y) { return x.t < y.t; });
    // 量程 witness 修订版（含拟合残差），仲裁中按到达时间启用
    struct RevInfo { std::string record; int rev; double arrival; AffineClock clk; double fit; long stable; int newRange; };
    std::vector<RevInfo> revs;
    for (const auto* w : scWit) {
      if (w->at("channel") != "range") continue;
      RevInfo ri; ri.record = w->at("record"); ri.rev = (int)L(*w, "revision"); ri.arrival = D(*w, "arrival");
      ri.stable = L(*w, "stable_tick"); ri.newRange = (int)L(*w, "new_range");
      ri.clk.t1 = L(*w, "anchor1_tick"); ri.clk.lo1 = D(*w, "anchor1_lo"); ri.clk.hi1 = D(*w, "anchor1_hi");
      ri.clk.t2 = L(*w, "anchor2_tick"); ri.clk.lo2 = D(*w, "anchor2_lo"); ri.clk.hi2 = D(*w, "anchor2_hi");
      ri.fit = 1e30;
      for (const auto& cf : fits) if (cf.rev == ri.rev && cf.arrival == ri.arrival) ri.fit = cf.resid;
      revs.push_back(ri);
    }
    struct Req { std::string port; double a, b; std::string range; double arrival; bool pending; bool dead; };
    std::vector<Req> reqs;
    bool committed = false; std::string committedTo;
    const RevInfo* accepted = nullptr; // 当前已到达且拟合合格的最新量程修订
    // 量程核定：0=合格 1=暂时待证 2=永久不符（解除）
    auto rangeCertified = [&](const Req& rq, std::string& why, double& tStable) -> int {
      if (rq.port == "main") return 0; // main-wide 直连 ±0.45，无档位问题
      if (!accepted) { why = "尚无拟合合格的量程 witness 修订"; return 1; }
      const auto st = accepted->clk.map(accepted->stable);
      tStable = 0.5 * (st.first + st.second);
      const int decl = std::stoi(rq.range);
      if (decl != accepted->newRange) {
        why = "声明档位 " + rq.range + " 与 witness 有效档 " + std::to_string(accepted->newRange)
            + " 永久不符（换挡来件只能证明预计区段，不能补做先前过载采样）";
        return 2;
      }
      if (rq.a < tStable - 1e-9) { // stable 前旧档前缀须未削顶
        Series tot = addS(addS(cr[useCand].sch[fitScheme][0].p.vBr, cr[useCand].sch[fitScheme][1].p.vBr),
                          cr[useCand].sch[fitScheme][2].p.vBr);
        Series y = moduleFilter(tot, useTau);
        if (peakAbs(y, rq.a, std::min(rq.b, tStable)) > 0.08) {
          why = "stable 前旧档区段存在削顶，后续来件不能补做";
          return 2;
        }
        why = "stable 前前缀未削顶；正式测点自 stable_tick 起 t=" + fmt(tStable, 3) + "（含盲区 0.015）";
      }
      return 0;
    };
    auto trySign = [&](Req& rq) {
      if (committed) { std::cout << "    拒签：终端已登记在 " << committedTo << "，同一场不再发另一端正式时段\n"; rq.dead = true; return; }
      for (const auto& o : reqs)
        if (o.pending && !o.dead && o.arrival < rq.arrival) {
          std::cout << "    暂缓：有更早未决请求（" << o.port << " @" << fmt(o.arrival, 2) << "）\n";
          rq.pending = true; return;
        }
      std::string why; double tStable = 0;
      const int rc = rangeCertified(rq, why, tStable);
      if (rc == 1) { rq.pending = true; std::cout << "    待证：" << why << "\n"; return; }
      if (rc == 2) { rq.dead = true; rq.pending = false; std::cout << "    解除：" << why << "\n"; return; }
      // 正式测点自 stable_tick 起
      const double effA = (rq.port == "branch") ? std::max(rq.a, tStable) : rq.a;
      FrameEval fe = rq.port == "main" ? mainF3(effA, rq.b) : FrameEval();
      FrameEval fb = rq.port == "branch" ? branchF3(effA, rq.b) : FrameEval();
      const bool phys = rq.port == "main" ? !fe.usable.empty() : !fb.usable.empty();
      if (!phys) {
        rq.pending = true;
        std::cout << "    待证：物理窗口不合格（主新峰=" << fmt(fe.newPeak) << " 支新峰=" << fmt(fb.newPeak) << "）\n";
        return;
      }
      committed = true;
      committedTo = rq.port + " [" + fmt(rq.a, 2) + "," + fmt(rq.b, 2) + "] " + rq.range;
      rq.pending = false;
      std::cout << "    签认：终端登记于 " << committedTo << "；连续未削顶稳定段 "
                << runStr(rq.port == "main" ? fe.usable : fb.usable) << "\n";
      if (!why.empty()) std::cout << "    说明：" << why << "\n";
    };
    for (const auto& ev : evs) {
      const auto& row = *ev.row;
      if (ev.kind == 1) {
        std::cout << "  @" << fmt(ev.t, 2) << " witness 来件 " << row.at("record") << " rev" << row.at("revision")
                  << "（" << row.at("channel") << "）";
        if (row.at("channel") == "range") {
          const RevInfo* ri = nullptr;
          for (const auto& r : revs) if (r.arrival == ev.t && r.record == row.at("record")) ri = &r;
          if (ri && ri->fit <= 0.004) {
            if (accepted && accepted->record == ri->record && ri->rev <= accepted->rev)
              std::cout << "：晚到同源修订不改写先前签认来源";
            else { accepted = ri; std::cout << "：量程时钟启用（rev" << ri->rev << "）"; }
          } else if (ri) std::cout << "：时钟拟合残差 " << fmt(ri->fit) << " 超差，不启用";
        }
        std::cout << "\n";
        for (auto& rq : reqs)
          if (rq.pending && !rq.dead) {
            std::cout << "    复核未决请求 " << rq.port << " [" << fmt(rq.a, 2) << "," << fmt(rq.b, 2) << "]:\n";
            Req tmp = rq; trySign(tmp); rq = tmp;
          }
        continue;
      }
      const std::string& act = row.at("action");
      if (act == "protect" || (act == "request" && row.at("frame") == "2")) {
        std::cout << "  @" << fmt(ev.t, 2) << " " << act << " " << row.at("port") << " 帧" << row.at("frame")
                  << " [" << row.at("start") << "," << row.at("end") << "] " << row.at("range") << "：登记（保留）\n";
      } else if (act == "request" && row.at("frame") == "3") {
        Req rq{row.at("port"), D(row, "start"), D(row, "end"), row.at("range"), ev.t, false, false};
        std::cout << "  @" << fmt(ev.t, 2) << " 请求 " << rq.port << " 帧3 [" << fmt(rq.a, 2) << "," << fmt(rq.b, 2)
                  << "] 档=" << rq.range << "\n";
        trySign(rq); reqs.push_back(rq);
      } else if (act == "confirm_deadline") {
        std::cout << "  @" << fmt(ev.t, 2) << " 确认截止 " << row.at("port") << " 帧3\n";
        for (auto& rq : reqs)
          if (rq.pending && !rq.dead && rq.port == row.at("port")) {
            rq.dead = true; rq.pending = false;
            std::cout << "    失效：逾签截止仍未签发，登记解除（该窗物理上本可签："
                      << (rq.port == "main" && !mainF3(rq.a, rq.b).usable.empty() ? "是" : "否") << "）\n";
          }
      } else if (act == "after" || act == "before") {
        std::cout << "  @" << fmt(ev.t, 2) << " 现场标尺记录(" << act << ") " << row.at("port") << " 档="
                  << row.at("range") << "：仅现场实际标尺记录"
                  << (act == "after" ? "；无 before 到达，不能确证旧标尺已退出" : "") << "\n";
      } else if (act == "query") {
        std::cout << "  @" << fmt(ev.t, 2) << " 查询 " << row.at("port") << " 帧3：";
        const bool signed3 = committed && committedTo.find(row.at("port")) == 0;
        std::cout << (signed3 ? "已签认" : "未签认") << "（终端状态：" << (committed ? committedTo : "空闲") << "）\n";
      }
    }

    // ---- 7. 登记 ----
    std::cout << "-- [7] 登记 --\n";
    std::cout << "  已签认（保留，到来件也不改写）：主端帧1 [1.25,1.56] main-wide；主端帧2 [3.40,4.03] main-wide";
    if (committed) std::cout << "；帧3 " << committedTo;
    std::cout << "\n";
    std::cout << "  两种终端派位对照（同一对照帧）：\n";
    {
      FrameEval fm = mainF3(4.30, 4.95), fb = branchF3(4.30, 4.95);
      std::cout << "    若派主端: 证书=主[4.30,4.95] main-wide 新峰=" << fmt(fm.newPeak)
                << " 可用=" << runStr(fm.usable) << "；随后支端请求不可签（终端已占）\n";
      std::cout << "    若派支端: 证书=支[4.30,4.95] 档2 新峰=" << fmt(fb.newPeak)
                << " 可用=" << runStr(fb.usable) << "；随后主端请求不可签（终端已占）\n";
    }
    std::cout << "  下一轮两案登记（均可单独试发再决定；来件补到后可解除尚未发出的登记）：\n";
    for (int s = 0; s < 2; ++s) {
      const RunOut& p1 = cr[useCand].sch[s][0]; const RunOut& p2 = cr[useCand].sch[s][1];
      const RunOut& q = cr[useCand].sch[s][2];
      Series rm = addS(p1.p.vMain, p2.p.vMain), rb = addS(p1.p.vBr, p2.p.vBr);
      FrameEval f2m = evalMain(p2.p.vMain, p1.p.vMain, rm, 3.40, 4.03, 0.055);
      FrameEval f2b = evalBranch(p2.p.vBr, p1.p.vBr, moduleFilter(rb, useTau), 0.23, 3.45, 4.12);
      FrameEval f3m = evalMain(q.p.vMain, rm, addS(rm, q.p.vMain), 4.30, 4.95, 0.055);
      FrameEval f3b = evalBranch(q.p.vBr, rb, moduleFilter(addS(rb, q.p.vBr), useTau), 0.23, 4.30, 4.95);
      std::cout << "    " << schemeName(s) << ": 帧2主可用=" << runStr(f2m.usable)
                << " 帧2支可用=" << runStr(f2b.usable) << " 追加帧主可用=" << runStr(f3m.usable)
                << " 支可用=" << runStr(f3b.usable) << "\n";
    }
    std::cout << "  改期须保留上一次取帧资格证明，不从另一帧取同名峰；本报告各帧证书均按各自配置独立出具。\n";
  }

  // ---------- 资源 ----------
  struct rusage ru; getrusage(RUSAGE_SELF, &ru);
  std::cout << "\npeak_rss_kib=" << ru.ru_maxrss << "\n";
  return 0;
}
