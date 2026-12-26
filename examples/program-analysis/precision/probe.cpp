// Input rows are zero and one masks for two independently chosen i4 values.
#include "llvm/Config/llvm-config.h"
#include "llvm/Support/KnownBits.h"
#include <iostream>
int main() {
  unsigned az, ao, bz, bo;
  std::cout << "LLVM " << LLVM_VERSION_STRING << "\n";
  while (std::cin >> az >> ao >> bz >> bo) {
    if ((az | ao | bz | bo) > 15 || (az & ao) || (bz & bo)) return 1;
    llvm::KnownBits a(4), b(4);
    a.Zero = llvm::APInt(4, az);
    a.One = llvm::APInt(4, ao);
    b.Zero = llvm::APInt(4, bz);
    b.One = llvm::APInt(4, bo);
    auto r = llvm::KnownBits::mul(a, b, false);
    std::cout << r.Zero.getZExtValue() << ' ' << r.One.getZExtValue() << '\n';
  }
  return 0;
}
