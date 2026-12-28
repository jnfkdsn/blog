// Host-only spot check against AscendNPU-IR 37c6ebc. No device intrinsics.
// Element types enter this helper only through sizeof.
#include <cstdint>
#include <iostream>
#include "Macro/common.h"
#include "Macro/params.h"

using Tile = DefaultTileParams<ArchType::ASCEND_V220, uint16_t, uint16_t, false, false>;
int main() {
  uint32_t m, n, k;
  while (std::cin >> m >> n >> k) {
    Coord<3> shape({m,k,n});  // Macro's coordinate order
    Coord<3> nominal({RoundUp<16>(m), RoundUp<16>(k), RoundUp<16>(n)});
    Tile tile(0,0,shape,Coord<2>({m,k}),Coord<2>({k,n}),shape,nominal);
    auto a = tile.tileASizeRound, b = tile.tileBSizeRound;
    std::cout << a[0] << ' ' << a[1] << ' ' << b[0] << ' ' << b[1] << '\n';
  }
}
