// clang++-14 -std=c++17 -fsyntax-only overload.cpp
constexpr int pick(short, double) { return 1; }
constexpr int pick(int, short) { return 2; }

constexpr short s = 1;
static_assert(pick(s, 1.0) == 1);
static_assert(pick(1, s) == 2);
#ifdef AMBIGUOUS
int result = pick(s, s);
#endif
