// netsim.hpp — 有损传输线网络时域求解器（Yee 交错网格，损耗精确半步积分）
// 物理契约见 protocol.md：V_t=-I_x/C-GV/C, I_t=-V_x/L-RI/L。
// 网络：seg1(0.6) --[接头串阻 r]--> seg2a(0.25) --T--> seg2b(0.45) --> 主端负载
//                                                +----> 支线(0.55) --> 支端负载
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

namespace bench {

constexpr double kPi = 3.14159265358979323846;

// 单条均匀有损线：V 在节点 0..N，I 在半节点（边）0..N-1
struct Line {
  int N = 0;
  double dx = 0, L = 0, C = 0, R = 0, G = 0;
  std::vector<double> V, I;
  double aI = 0, bI = 0, aV = 0, bV = 0; // 更新系数（损耗精确半步）
  void setup(int n, double len, double l, double c, double r, double g, double dt) {
    N = n; dx = len / n; L = l; C = c; R = r; G = g;
    V.assign(N + 1, 0.0); I.assign(N, 0.0);
    const double beta = R * dt / (2 * L), gamma = G * dt / (2 * C);
    aI = (1 - beta) / (1 + beta); bI = dt / (L * dx) / (1 + beta);
    aV = (1 - gamma) / (1 + gamma); bV = dt / (C * dx) / (1 + gamma);
  }
  void updateI() {
    for (int i = 0; i < N; ++i) I[i] = aI * I[i] - bI * (V[i + 1] - V[i]);
  }
  void updateVinterior() {
    for (int i = 1; i < N; ++i) V[i] = aV * V[i] - bV * (I[i] - I[i - 1]);
  }
};

struct NetParams {
  double rser;    // 接头串联电阻（0.05 / 0.15）
  double zbr0;    // 切换前支端负载
  double zbr1;    // 切换后支端负载（不改载时 = zbr0）
  double tchange; // 负载切换时刻（很大表示不切换）
};
constexpr double kZMain = 1.15; // 主端负载

struct Grid { int n1, n2a, n2b, nb; };
inline Grid makeGrid(int total) {
  // 长度 0.6 / 0.25 / 0.45 / 0.55（合计 1.85）按比例分配，总数精确等于 total
  Grid g;
  g.n1 = std::max(8, (int)std::llround(total * 0.6 / 1.85));
  g.n2a = std::max(8, (int)std::llround(total * 0.25 / 1.85));
  g.n2b = std::max(8, (int)std::llround(total * 0.45 / 1.85));
  g.nb = std::max(8, total - g.n1 - g.n2a - g.n2b);
  return g;
}

struct Series {
  double dt = 1.0;
  std::vector<double> y;
};

struct ProbeOut {
  Series vSrc, vJA, vT, vMain, vBr; // 源端 / 接头后侧 / 分支点 / 主端 / 支端 电压
  Series iSrc, iMain, iBr;          // 端口电流
};

struct EnergyOut {
  double ein = 0, ediss = 0, estore = 0, residual = 0;
};

struct RunOut {
  double dt = 0;
  ProbeOut p;
  EnergyOut e;
};

inline double sourcePulse(double u) { // 半正弦脉冲：幅 0.4、持续 0.16
  if (u <= 0.0 || u >= 0.16) return 0.0;
  return 0.4 * std::sin(kPi * u / 0.16);
}

// sends: 各次发送时刻；record: 记录探针；ledger: 同时做能量账
inline RunOut runNet(const NetParams& np, const std::vector<double>& sends, Grid g,
                     double tEnd, bool record, bool ledger) {
  RunOut out;
  Line s1, s2a, s2b, br;
  const double dx1 = 0.6 / g.n1, dx2a = 0.25 / g.n2a, dx2b = 0.45 / g.n2b, dxb = 0.55 / g.nb;
  const double dxmin = std::min(std::min(dx1, dx2a), std::min(dx2b, dxb));
  const int steps = std::max(1, (int)std::llround(tEnd / (0.999 * dxmin)));
  const double dt = tEnd / steps; // v=1/sqrt(LC)=1 全线一致，cfl<=0.999
  s1.setup(g.n1, 0.6, 1, 1, 0.08, 0.08, dt);
  s2a.setup(g.n2a, 0.25, 1, 1, 0.08, 0.08, dt);
  s2b.setup(g.n2b, 0.45, 1, 1, 0.08, 0.08, dt);
  br.setup(g.nb, 0.55, 1.25, 0.8, 0.08, 0.08, dt);
  out.dt = dt;
  auto srcWave = [&](double tt) {
    double s = 0;
    for (double ts : sends) s += sourcePulse(tt - ts);
    return s;
  };

  // 边界常量
  const double Z0 = 1.0; // sqrt(L/C) 主线
  const double Cw0 = s1.C * s1.dx / 2, Gw0 = s1.G * s1.dx / 2;
  const double srcA = Cw0 / dt + Gw0 / 2 + 0.5 / Z0, srcB = Cw0 / dt - Gw0 / 2 - 0.5 / Z0;
  // J1 接头：两侧半格电容 CJ/CA 经串阻 r 连接。差模时间常数 r*C_h/2 (~1e-5) 远小于
  // dt，为刚性；对 2x2 线性系统 dV/dt = -C^{-1}KV + C^{-1}f 在半时刻电流 f 为中心下
  // 做精确指数积分：V' = Vss + E(V - Vss)，Vss = K^{-1}f，E = exp(-C^{-1}K dt)。
  const double CJ = s1.C * s1.dx / 2, GJ = s1.G * s1.dx / 2;   // J1 seg1 侧半格
  const double CA = s2a.C * s2a.dx / 2, GA = s2a.G * s2a.dx / 2; // J1 seg2a 侧半格
  const double rr = np.rser, ir = 1.0 / rr;
  const double A11 = -(ir + GJ) / CJ, A12 = ir / CJ;
  const double A21 = ir / CA, A22 = -(ir + GA) / CA;
  const double mu = (A11 + A22) / 2;
  const double del = std::sqrt(((A11 - A22) / 2) * ((A11 - A22) / 2) + A12 * A21);
  double E11, E12, E21, E22;
  if (mu * dt > -350.0) { // exp(A dt) = e^{μdt}(cosh(δdt) I + sinh(δdt)/δ (A-μI))
    const double emu = std::exp(mu * dt), ch = std::cosh(del * dt), sh = std::sinh(del * dt) / del;
    E11 = emu * (ch + sh * (A11 - mu)); E12 = emu * sh * A12;
    E21 = emu * sh * A21; E22 = emu * (ch + sh * (A22 - mu));
  } else { // 极限：差模瞬时衰减，只余共模投影（本台架 r>=0.05 不会走到）
    const double lc = mu - del, ld = mu + del; // 特征值（lc 共模, ld 差模）
    const double ec = std::exp(lc * dt) / (lc - ld);
    E11 = ec * (A11 - ld); E12 = ec * A12; E21 = ec * A21; E22 = ec * (A22 - ld);
  }
  const double kdet = (ir + GJ) * (ir + GA) - ir * ir;
  const double Ki11 = (ir + GA) / kdet, Ki12 = ir / kdet, Ki22 = (ir + GJ) / kdet;
  const double CT = s2a.C * s2a.dx / 2 + s2b.C * s2b.dx / 2 + br.C * br.dx / 2;
  const double GT = s2a.G * s2a.dx / 2 + s2b.G * s2b.dx / 2 + br.G * br.dx / 2;
  const double tA = CT / dt + GT / 2, tB = CT / dt - GT / 2;
  const double CwM = s2b.C * s2b.dx / 2, GwM = s2b.G * s2b.dx / 2;
  const double mA = CwM / dt + GwM / 2 + 1 / (2 * kZMain), mB = CwM / dt - GwM / 2 - 1 / (2 * kZMain);
  const double CwB = br.C * br.dx / 2, GwB = br.G * br.dx / 2;

  if (record) {
    auto alloc = [&](Series& s) { s.dt = dt; s.y.reserve(steps + 1); };
    alloc(out.p.vSrc); alloc(out.p.vJA); alloc(out.p.vT); alloc(out.p.vMain); alloc(out.p.vBr);
    alloc(out.p.iSrc); alloc(out.p.iMain); alloc(out.p.iBr);
  }

  // 能量账状态
  std::vector<double> ip1, ipa, ipb, ipbr;
  if (ledger) { ip1.resize(g.n1); ipa.resize(g.n2a); ipb.resize(g.n2b); ipbr.resize(g.nb); }
  double ein = 0, ediss = 0, estore = 0;
  double prevSrc = 0, prevDis = 0; bool havePrev = false;

  auto lineLoss = [](const Line& L, const std::vector<double>& ip) {
    double s = 0;
    for (int i = 0; i < L.N; ++i) {
      const double ih = 0.5 * (ip[i] + L.I[i]);
      s += L.R * L.dx * ih * ih;
    }
    for (int i = 0; i <= L.N; ++i) {
      const double w = (i == 0 || i == L.N) ? 0.5 : 1.0;
      s += w * L.G * L.dx * L.V[i] * L.V[i];
    }
    return s;
  };
  auto storeE = [](const Line& L, const std::vector<double>& ip) {
    double s = 0;
    for (int i = 0; i < L.N; ++i) {
      const double ih = 0.5 * (ip[i] + L.I[i]);
      s += L.L * L.dx * ih * ih / 2;
    }
    for (int i = 0; i <= L.N; ++i) {
      const double w = (i == 0 || i == L.N) ? 0.5 : 1.0;
      s += w * L.C * L.dx * L.V[i] * L.V[i] / 2;
    }
    return s;
  };
  // 在 updateI 之后、updateV 之前调用：V 仍是 V^n，Iprev/I 夹出 I^n
  auto ledgerMid = [&](double tt) {
    const double v0 = s1.V[0];
    const double psrc = v0 * (2 * srcWave(tt) - v0) / Z0;
    const double zbr = (tt >= np.tchange) ? np.zbr1 : np.zbr0;
    const double vM = s2b.V[s2b.N], vB = br.V[br.N];
    const double vJ = s1.V[s1.N], vA = s2a.V[0];
    double pdis = vM * vM / kZMain + vB * vB / zbr
                + (vJ - vA) * (vJ - vA) / np.rser
                + lineLoss(s1, ip1) + lineLoss(s2a, ipa) + lineLoss(s2b, ipb) + lineLoss(br, ipbr);
    estore = storeE(s1, ip1) + storeE(s2a, ipa) + storeE(s2b, ipb) + storeE(br, ipbr);
    // J1 准稳态消去修正：VA 半格电容/电导并入 J 节点（权重按 vJ 计、VA 不计）
    estore += s2a.C * s2a.dx / 4 * (vJ * vJ - vA * vA);
    pdis += s2a.G * s2a.dx / 2 * (vJ * vJ - vA * vA);
    if (havePrev) { ein += 0.5 * (psrc + prevSrc) * dt; ediss += 0.5 * (pdis + prevDis) * dt; }
    prevSrc = psrc; prevDis = pdis; havePrev = true;
  };

  auto recordNow = [&]() {
    if (!record) return;
    out.p.vSrc.y.push_back(s1.V[0]);
    out.p.vJA.y.push_back(s2a.V[0]);
    out.p.vT.y.push_back(s2b.V[0]);
    out.p.vMain.y.push_back(s2b.V[s2b.N]);
    out.p.vBr.y.push_back(br.V[br.N]);
    out.p.iSrc.y.push_back(s1.I[0]);
    out.p.iMain.y.push_back(s2b.I[s2b.N - 1]);
    out.p.iBr.y.push_back(br.I[br.N - 1]);
  };

  auto copyI = [&](std::vector<double>& dst, const Line& L) {
    if (ledger) std::copy(L.I.begin(), L.I.end(), dst.begin());
  };

  double t = 0;
  recordNow();
  for (int n = 0; n < steps; ++n) {
    copyI(ip1, s1); copyI(ipa, s2a); copyI(ipb, s2b); copyI(ipbr, br);
    s1.updateI(); s2a.updateI(); s2b.updateI(); br.updateI();
    if (ledger) ledgerMid(t);
    s1.updateVinterior(); s2a.updateVinterior(); s2b.updateVinterior(); br.updateVinterior();
    const double tn = t + dt;
    // 源端：给定入射行波、返回行波可离开（Thevenin 2s 串 Z0）
    s1.V[0] = (srcB * s1.V[0] + (srcWave(tn) + srcWave(t)) / Z0 - s1.I[0]) / srcA;
    // J1：串阻接头 2x2 精确指数积分（半步电流为中心）
    {
      const double f1 = s1.I[s1.N - 1], f2 = -s2a.I[0];
      const double vs1 = Ki11 * f1 + Ki12 * f2, vs2 = Ki12 * f1 + Ki22 * f2;
      const double dJ = s1.V[s1.N] - vs1, dA = s2a.V[0] - vs2;
      s1.V[s1.N] = vs1 + E11 * dJ + E12 * dA;
      s2a.V[0] = vs2 + E21 * dJ + E22 * dA;
    }
    // T 分支点：电位连续、电流守恒
    {
      const double nvT = (tB * s2b.V[0] + s2a.I[s2a.N - 1] - s2b.I[0] - br.I[0]) / tA;
      s2a.V[s2a.N] = nvT; s2b.V[0] = nvT; br.V[0] = nvT;
    }
    // 主端负载 V = Z I_out
    s2b.V[s2b.N] = (mB * s2b.V[s2b.N] + s2b.I[s2b.N - 1]) / mA;
    // 支端负载（可在 tchange 切换）
    {
      const double zbr = (tn >= np.tchange) ? np.zbr1 : np.zbr0;
      const double bA = CwB / dt + GwB / 2 + 1 / (2 * zbr), bB = CwB / dt - GwB / 2 - 1 / (2 * zbr);
      br.V[br.N] = (bB * br.V[br.N] + br.I[br.N - 1]) / bA;
    }
    t = tn;
    recordNow();
  }
  if (ledger) { // 末尾补半步以闭合 t=T 的能量账
    copyI(ip1, s1); copyI(ipa, s2a); copyI(ipb, s2b); copyI(ipbr, br);
    s1.updateI(); s2a.updateI(); s2b.updateI(); br.updateI();
    ledgerMid(t);
    out.e.ein = ein; out.e.ediss = ediss; out.e.estore = estore;
    out.e.residual = std::fabs(estore - (ein - ediss)) / std::max(ein, 1e-30);
  }
  return out;
}

// 均匀周期有损线参考解数值复核：L=C=1, R=G=d, V(x,0)=a sin(2πx), I=V
// 精确解 a e^{-d t} sin(2π(x-t))（无失真线）
inline void runReference(int M, double a, double d, double tEnd,
                         const std::vector<std::pair<double, double>>& pts,
                         double& rms, double& maxerr) {
  const double dx = 1.0 / M;
  const int steps = std::max(1, (int)std::llround(tEnd / (0.999 * dx)));
  const double dt = tEnd / steps;
  const double beta = d * dt / 2, gamma = d * dt / 2;
  const double aI = (1 - beta) / (1 + beta), bI = dt / dx / (1 + beta);
  const double aV = (1 - gamma) / (1 + gamma), bV = dt / dx / (1 + gamma);
  std::vector<double> V(M), I(M);
  for (int i = 0; i < M; ++i) {
    V[i] = a * std::sin(2 * kPi * i * dx);
    I[i] = a * std::exp(d * dt / 2) * std::sin(2 * kPi * ((i + 0.5) * dx + dt / 2));
  }
  for (int n = 0; n < steps; ++n) {
    for (int i = 0; i < M; ++i) I[i] = aI * I[i] - bI * (V[(i + 1) % M] - V[i]);
    for (int i = 0; i < M; ++i) V[i] = aV * V[i] - bV * (I[i] - I[(i - 1 + M) % M]);
  }
  double se = 0; maxerr = 0;
  for (const auto& pt : pts) {
    const double x = pt.first;
    const int i = std::min(M - 1, (int)(x / dx));
    const double f = x / dx - i;
    const double v = V[i] * (1 - f) + V[(i + 1) % M] * f;
    const double err = v - pt.second;
    se += err * err;
    maxerr = std::max(maxerr, std::fabs(err));
  }
  rms = std::sqrt(se / pts.size());
}

} // namespace bench
