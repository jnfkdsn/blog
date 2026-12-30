#pragma once
#include "mt.h"
#include <algorithm>
#include <array>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

using std::string;
using Data = std::vector<float>;
using Run = decltype(&mt_run_v1);
using Pause = std::function<void()>;
enum class Entry { Linear, Center };

inline void require(bool ok, const string &why) {
  if (!ok) throw std::runtime_error(why);
}

// rows is already bounded at the public boundary. A zero columns argument
// here denotes the one-dimensional bias vector, not a zero-length axis.
inline MtTensor view(const float *p, int rows, int cols = 0) {
  int n = cols ? cols : 1;
  return {const_cast<float *>(p), sizeof(float)*rows*n, MT_CPU, MT_F32,
          cols ? 2 : 1, {rows, n}, {n, 1}};
}

struct Parameters {
  using Weight = std::array<float, 6>;
  using Bias = std::array<float, 2>;
  const int generation;
  const Weight w;
  const Bias b;

  Parameters(int g, Weight w, Bias b) : generation(g), w(w), b(b) {}
  // The input ABI borrows all three arrays read-only.
  const Weight &pack() const {
    std::call_once(once, [this] {
      for (int j=0; j<2; ++j)
        for (int k=0; k<3; ++k) p[j*3+k] = w[k*2+j];
      ++builds;
    });
    return p;
  }
  int countAfterJoin() const { return builds; }
private:
  mutable Weight p;
  mutable std::once_flag once;
  mutable int builds = 0;
};

struct Variant {
  const char *name;
  int rows, align;
  const char *graphs[3];
};
struct Answer {
  Data y, mu;
  string version;
  int generation, calls = 0;
};

// One row block. Inputs are borrowed. y and mu are disjoint slices of the
// answer. Only c is owned by this frame. A failed call unwinds the whole answer.
struct Frame {
  int n;
  const std::array<Run, 3> &run;
  const Parameters *parameters;
  const float *x;
  float *y, *mu;
  Answer &result;
  const Pause *pause;
  Data c;
  bool done = false;

  void invoke(int i, std::initializer_list<MtTensor> in, std::initializer_list<MtTensor> out) {
    int status = run[i](in.begin(), in.size(), out.begin(), out.size());
    require(status == MT_OK, "kernel error " + std::to_string(status));
    ++result.calls;
  }
  void allocate() { c.resize(n*2); }
  void dot() {
    auto w = n == 4 ? view(parameters->pack().data(), 2, 3)
                    : view(parameters->w.data(), 3, 2);
    invoke(0, {view(x,n,3), w}, {view(c.data(),n,2)});
    if (pause) (*pause)();
  }
  void post() {
    invoke(1, {view(c.data(),n,2), view(parameters->b.data(),2)}, {view(y,n,2)});
  }
  void release() { Data().swap(c); }
  void center() {
    invoke(2, {view(x,n,3)}, {view(y,n,3), view(mu,n,1)});
  }
  void finishY() { require(!mu && c.empty(), "linear return"); done = true; }
  void finishPair() { require(mu != nullptr, "center return"); done = true; }
};
struct Step {
  const char *instruction;
  void (Frame::*action)();
};
