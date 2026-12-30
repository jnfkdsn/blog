#pragma once
#include <future>
#include <iomanip>

static constexpr Parameters::Weight w7{2,-1, 3,2, -1,4}, w8{4,-1, 3,2, -1,4};
static constexpr Parameters::Bias b7{1,-1}, b8{10,3};

// view() describes the requested slice. Only its owner knows the capacity.
static constexpr int maxOffset = 3;
using Sample = std::array<float, 3*high + maxOffset>;

static MtTensor sampleView(const Sample &input, int offset, int rows) {
  require(low <= rows && rows <= high && 0 <= offset &&
          size_t(offset) + 3*rows <= input.size(), "test input capacity");
  return view(input.data()+offset, rows, 3);
}

static void verify(const Answer &a, MtTensor x, Entry entry,
                   Parameters::Weight w, Parameters::Bias b) {
  // The test data are finite. Separate products and sums, including the
  // initial +0. Compilation of this caller disables FP contraction too.
  auto m = x.size[0];
  for (int i=0; i<m; ++i) {
    if (entry == Entry::Linear) {
      for (int j=0; j<2; ++j) {
        float v = 0;
        for (int k=0; k<3; ++k) v += x.data[3*i+k] * w[2*k+j];
        require(a.y.at(2*i+j) == std::max(0.f, v+b[j]), "linear result");
      }
    } else {
      float v = 0;
      for (int k=0; k<3; ++k) v += x.data[3*i+k];
      float mu = v / 3;
      require(a.mu.at(i) == mu, "mean");
      for (int j=0; j<3; ++j)
        require(a.y.at(3*i+j) == x.data[3*i+j]-mu, "center result");
    }
  }
}

static void check(Service &s) {
  s.publish(7,w7,b7);
  alignas(16) Sample input;
  for (int i=0; i<int(input.size()); ++i) input[i] = (i*7 % 11 - 4)*.25f;
  int calls = 0;
  for (int m=low; m<=high; ++m)
    for (int offset=0; offset<=maxOffset; ++offset)
      for (Entry entry : {Entry::Linear, Entry::Center}) {
        auto x = sampleView(input,offset,m);
        auto a = s.call(entry, false, x), b = s.call(entry, true, x);
        verify(a, x, entry, w7,b7);
        verify(b, x, entry, w7,b7);
        bool fast = s.hasFour() && m%4 == 0 && !offset;
        int expected = m/(fast ? 4 : 1) * (entry == Entry::Linear ? 2 : 1);
        require(a.version == (fast ? "four" : "one") && a.version == b.version &&
                a.calls == expected && b.calls == expected, "dispatch");
        float y0 = b.y.front();
        a.y.front() = 1234;
        require(b.y.front() == y0, "shared results");
        if (!a.mu.empty()) require(a.mu.front() != 1234, "shared mean");
        calls += 2;
      }
  auto bad = sampleView(input,0,2);
  int rejected = 0;
  for (int i=0; i<6; ++i) {
    auto x = bad;
    switch (i) {
      case 0: x.size[0] = 1; break;
      case 1: x.size[0] = 9; break;
      case 2: x.size[1] = 2; break;
      case 3: x.bytes -= 1; break;
      case 4: x.stride[0] = 4; break;
      case 5: x.size[0] = INT64_MAX;
    }
    for (bool plan : {false,true}) {
      try { (void)s.call(Entry::Linear,plan,x); }
      catch (const std::runtime_error &) { ++rejected; }
    }
  }
  require(rejected == 12, "missed rejection");
  std::cout << "four=" << s.hasFour() << " checked=" << calls
            << " invalid=" << rejected << " packs=" << s.snapshot()->countAfterJoin() << '\n';
}

// Pause *inside* a real old request after its first product. The second
// thread must be able to publish, rebind and retire before the first returns.
static void history(Service &s) {
  alignas(16) Sample input = {1,0,0};
  for (int i=3; i<int(input.size()); ++i) input[i] = (i%7)-2;
  const bool four = s.hasFour();
  s.publish(7,w7,b7);
  auto perform = [&](bool plan, int m, int shift, Pause pause = {}) {
    auto x = sampleView(input,shift,m);
    auto a = s.call(Entry::Linear,plan,x,pause);
    bool old = a.generation == 7;
    verify(a,x,Entry::Linear,old ? w7 : w8,old ? b7 : b8);
    return a;
  };
  auto log = [](const char *label, const Answer &a) {
    std::cout << label << " g=" << a.generation << " version=" << a.version
              << " calls=" << a.calls << " first=" << a.y.front() << '\n';
  };
  log("plan 7", perform(true,7,0));
  log("direct 8+4B", perform(false,8,1));
  std::promise<void> ready, resume;
  auto release = resume.get_future().share();
  auto pending = std::async(std::launch::async, [&] {
    try {
      return perform(true,8,0,[&] { ready.set_value(); release.wait(); });
    } catch (...) {
      try { ready.set_exception(std::current_exception()); }
      catch (const std::future_error &) {}
      throw;
    }
  });
  ready.get_future().get();
  std::weak_ptr<const Parameters> old;
  std::weak_ptr<const Code> retired;
  try {
    std::cout << "paused after dot g=7 packs=" << s.snapshot()->countAfterJoin() << '\n';
    old = s.publish(8,w8,b8);
    auto next = perform(false,8,0);
    log("direct 8", next);
    log("plan 4", perform(true,4,0));
    require(next.generation == 8 && next.y[0] == 14 &&
            s.snapshot()->countAfterJoin() == int(four), "new snapshot");
    retired = s.retire();
    auto later = perform(true,8,0);
    log("after retire 8", later);
    require(later.version == "one" && later.y == next.y, "retirement");
    require(!old.expired() && retired.expired() == !four, "early release");
    std::cout << "before resume: g7=" << !old.expired() << " four=" << !retired.expired()
              << " g8 packs=" << s.snapshot()->countAfterJoin() << '\n';
  } catch (...) { resume.set_value(); throw; }
  resume.set_value();
  auto completed = pending.get();
  log("old plan 8", completed);
  require(completed.generation == 7 && completed.y[0] == 3 &&
          old.expired() && retired.expired(), "last owner");
  std::cout << "after join: g7=0 four=0\n";
}

static void request(Service &s, const string &op) {
  string path;
  int rows;
  require(bool(std::cin >> path >> rows) && (path == "plan" || path == "direct")
          && low <= rows && rows <= high, "path or batch");
  alignas(16) float x[3*high];
  auto number = []() {
    float v;
    require(bool(std::cin >> v), "expected float");
    return v;
  };
  for (int i=0; i<rows*3; ++i) x[i] = number();
  if (op == "linear") {
    Parameters::Weight w;
    Parameters::Bias b;
    for (float &v : w) v = number();
    for (float &v : b) v = number();
    s.publish(1,w,b);
  }
  Answer a = s.call(op=="linear" ? Entry::Linear : Entry::Center,
                    path=="plan", view(x,rows,3));
  std::cout << a.version << " " << a.calls << '\n' << std::setprecision(9);
  for (const auto *v : {&a.y, &a.mu}) if (!v->empty()) {
    for (float f : *v) std::cout << f << ' ';
    std::cout << '\n';
  }
}
