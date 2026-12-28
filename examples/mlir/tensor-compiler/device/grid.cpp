// Host-only check for 58.4. The inputs fit into one outer K tile.
// Use the M and N tile sizes from calcTiling in GlobalMmad.cpp at 37c6ebc.
#include <cstdint>
#include <iostream>
#include "Macro/swizzle.h"

static void blocks(uint32_t m, uint32_t n, uint32_t k) {
  constexpr uint32_t mTile = 256, nTile = 128;
  GemmSwizzle grid(m, k, n, mTile, nTile, /*blockDim=*/1);
  for (uint32_t task = 0; task < grid.mLoops * grid.nLoops; ++task) {
    uint32_t b, mi, ki, ni, rows, depth, cols;
    grid.get_block_offset(task, b, mi, ki, ni);
    grid.get_block_size(mi, ki, ni, rows, depth, cols);
    // Print in M, N, K order for the shape probe in params.cpp.
    std::cout << rows << ' ' << cols << ' ' << depth << '\n';
  }
}

int main() {
  blocks(16, 16, 16);
  blocks(128, 256, 145);
}
