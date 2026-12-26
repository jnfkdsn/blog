// Optional CPU comparison, LLVM 14 API. Two independent, defined i4 inputs.
#include <llvm/Config/llvm-config.h>
#include <llvm/Support/KnownBits.h>
#include <cstdlib>
#include <iostream>
#include <vector>
using llvm::APInt;
using llvm::KnownBits;

struct Pattern {
  KnownBits bits{4};
  std::vector<unsigned> values;
  Pattern(unsigned z, unsigned o) {
    bits.Zero = APInt(4, z);
    bits.One = APInt(4, o);
    for (unsigned x=0; x<16; ++x)
      if ((x & z)==0 && (x & o)==o) values.push_back(x);
  }
};

struct Score {
  unsigned known=0, exact=0, count=0;
  void record(const KnownBits &result, const Pattern &a, const Pattern &b, bool add, bool same=false) {
    unsigned z=15, o=15;
    for (auto x:a.values) for (auto y:b.values) {
      if (same && x!=y) continue;
      unsigned v=(add?x+y:x*y)&15;
      z &= ~v;
      o &= v;
    }
    unsigned rz=result.Zero.getZExtValue(), ro=result.One.getZExtValue();
    if ((rz & ~z) || (ro & ~o)) {
      std::cerr << "unsound masks\n";
      std::exit(1);
    }
    known += (result.Zero | result.One).countPopulation();
    exact += rz==z && ro==o;
    ++count;
  }
  void print(const char *name) const {
    std::cout << name << " cases " << count << " known " << known << " exact " << exact << "\n";
  }
};
int main() {
  std::cout << "LLVM " << LLVM_VERSION_STRING << " support / i4\n";
  std::vector<Pattern> pat;
  for (unsigned z=0; z<16; ++z) for (unsigned o=0; o<16; ++o)
    if (!(z&o)) pat.emplace_back(z,o);
  Score add, mul, square;
  for (auto &a:pat) {
    for (auto &b:pat) {
      add.record(KnownBits::computeForAddSub(true,false,a.bits,b.bits),a,b,true);
      mul.record(KnownBits::mul(a.bits,b.bits),a,b,false);
    }
    square.record(KnownBits::mul(a.bits,a.bits,true),a,a,false,true);
  }
  add.print("add");
  mul.print("mul");
  square.print("square");
  Pattern residue(1,2);
  for (bool same:{false,true}) {
    KnownBits r=KnownBits::mul(residue.bits,residue.bits,same);
    std::cout << "2 mod 4 x 2 mod 4, SelfMultiply=" << same << " zero="
              << r.Zero.getZExtValue() << " one=" << r.One.getZExtValue() << "\n";
  }
  KnownBits x(4);
  for (bool same:{false,true}) {
    KnownBits r=KnownBits::mul(x,x,same);
    std::cout << "unknown x unknown, SelfMultiply=" << same << " zero="
              << r.Zero.getZExtValue() << " one=" << r.One.getZExtValue() << "\n";
  }
}
