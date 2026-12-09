#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace aofc {

using Card = int8_t;

constexpr int CAT_HIGH_CARD = 0;
constexpr int CAT_ONE_PAIR = 1;
constexpr int CAT_TWO_PAIR = 2;
constexpr int CAT_TRIPS = 3;
constexpr int CAT_STRAIGHT = 4;
constexpr int CAT_FLUSH = 5;
constexpr int CAT_FULL_HOUSE = 6;
constexpr int CAT_QUADS = 7;
constexpr int CAT_STRAIGHT_FLUSH = 8;

constexpr std::array<int32_t, 10> STRAIGHT_MASKS = {
    0b1111100000000, // A-K-Q-J-T
    0b0111110000000, // K-Q-J-T-9
    0b0011111000000, // Q-J-T-9-8
    0b0001111100000, // J-T-9-8-7
    0b0000111110000, // T-9-8-7-6
    0b0000011111000, // 9-8-7-6-5
    0b0000001111100, // 8-7-6-5-4
    0b0000000111110, // 7-6-5-4-3
    0b0000000011111, // 6-5-4-3-2
    0b1000000001111, // A-5-4-3-2
};

constexpr std::array<int32_t, 10> STRAIGHT_HIGH = {14, 13, 12, 11, 10, 9, 8, 7, 6, 5};

struct EvalTables {
  std::array<uint8_t, 8192> popcount{};
  std::array<int32_t, 8192> flush_score{};
  std::array<int32_t, 8192> unique5_score{};

  EvalTables() {
    for (int mask = 0; mask < 8192; ++mask) {
      int bits = __builtin_popcount(static_cast<unsigned>(mask));
      popcount[mask] = static_cast<uint8_t>(bits);
      if (bits != 5) continue;

      int straight_high = 0;
      for (int i = 0; i < 10; ++i) {
        if (mask == STRAIGHT_MASKS[i]) {
          straight_high = STRAIGHT_HIGH[i];
          break;
        }
      }

      if (straight_high > 0) {
        flush_score[mask] = (CAT_STRAIGHT_FLUSH << 20) | (straight_high << 16);
        unique5_score[mask] = (CAT_STRAIGHT << 20) | (straight_high << 16);
      } else {
        int32_t packed = 0;
        int shift = 16;
        for (int r = 12; r >= 0; --r) {
          if ((mask & (1 << r)) != 0) {
            packed |= (r + 2) << shift;
            shift -= 4;
          }
        }
        flush_score[mask] = (CAT_FLUSH << 20) | packed;
        unique5_score[mask] = (CAT_HIGH_CARD << 20) | packed;
      }
    }
  }
};

inline const EvalTables& tables() {
  static const EvalTables t;
  return t;
}

inline int score_category(int32_t s) { return (s >> 20) & 0xf; }
inline int score_v0(int32_t s) { return (s >> 16) & 0xf; }
inline int score_v1(int32_t s) { return (s >> 12) & 0xf; }

inline int32_t eval5(Card c0, Card c1, Card c2, Card c3, Card c4) {
  const auto& tbl = tables();
  const int s0 = c0 & 3;
  const bool is_flush =
      ((c1 & 3) == s0) && ((c2 & 3) == s0) && ((c3 & 3) == s0) && ((c4 & 3) == s0);

  const int r0i = c0 >> 2;
  const int r1i = c1 >> 2;
  const int r2i = c2 >> 2;
  const int r3i = c3 >> 2;
  const int r4i = c4 >> 2;

  const int mask =
      (1 << r0i) | (1 << r1i) | (1 << r2i) | (1 << r3i) | (1 << r4i);

  if (is_flush) return tbl.flush_score[mask];
  if (tbl.popcount[mask] == 5) return tbl.unique5_score[mask];

  int a = r0i + 2, b = r1i + 2, c = r2i + 2, d = r3i + 2, e = r4i + 2;
  auto cmp_swap = [](int& x, int& y) {
    if (x < y) {
      int t = x;
      x = y;
      y = t;
    }
  };
  cmp_swap(a, b);
  cmp_swap(d, e);
  cmp_swap(c, e);
  cmp_swap(c, d);
  cmp_swap(a, d);
  cmp_swap(a, c);
  cmp_swap(b, e);
  cmp_swap(b, d);
  cmp_swap(b, c);

  if (a == d) return (CAT_QUADS << 20) | (a << 16) | (e << 12);
  if (b == e) return (CAT_QUADS << 20) | (b << 16) | (a << 12);

  if (a == c && d == e) return (CAT_FULL_HOUSE << 20) | (a << 16) | (d << 12);
  if (a == b && c == e) return (CAT_FULL_HOUSE << 20) | (c << 16) | (a << 12);

  if (a == c) return (CAT_TRIPS << 20) | (a << 16) | (d << 12) | (e << 8);
  if (b == d) return (CAT_TRIPS << 20) | (b << 16) | (a << 12) | (e << 8);
  if (c == e) return (CAT_TRIPS << 20) | (c << 16) | (a << 12) | (b << 8);

  if (a == b && c == d) return (CAT_TWO_PAIR << 20) | (a << 16) | (c << 12) | (e << 8);
  if (a == b && d == e) return (CAT_TWO_PAIR << 20) | (a << 16) | (d << 12) | (c << 8);
  if (b == c && d == e) return (CAT_TWO_PAIR << 20) | (b << 16) | (d << 12) | (a << 8);

  if (a == b) return (CAT_ONE_PAIR << 20) | (a << 16) | (c << 12) | (d << 8) | (e << 4);
  if (b == c) return (CAT_ONE_PAIR << 20) | (b << 16) | (a << 12) | (d << 8) | (e << 4);
  if (c == d) return (CAT_ONE_PAIR << 20) | (c << 16) | (a << 12) | (b << 8) | (e << 4);
  return (CAT_ONE_PAIR << 20) | (d << 16) | (a << 12) | (b << 8) | (c << 4);
}

inline int32_t eval3(Card c0, Card c1, Card c2) {
  int a = (c0 >> 2) + 2;
  int b = (c1 >> 2) + 2;
  int c = (c2 >> 2) + 2;
  if (a < b) std::swap(a, b);
  if (b < c) std::swap(b, c);
  if (a < b) std::swap(a, b);
  if (a == c) return (CAT_TRIPS << 20) | (a << 16);
  if (a == b) return (CAT_ONE_PAIR << 20) | (a << 16) | (c << 12);
  if (b == c) return (CAT_ONE_PAIR << 20) | (b << 16) | (a << 12);
  return (CAT_HIGH_CARD << 20) | (a << 16) | (b << 12) | (c << 8);
}

inline int top_royalty(int32_t score) {
  int cat = score_category(score);
  int v0 = score_v0(score);
  if (cat == CAT_ONE_PAIR) return v0 >= 6 ? v0 - 5 : 0;
  if (cat == CAT_TRIPS) return v0 + 8;
  return 0;
}

inline int mid_royalty(int32_t score) {
  switch (score_category(score)) {
    case CAT_TRIPS: return 2;
    case CAT_STRAIGHT: return 4;
    case CAT_FLUSH: return 8;
    case CAT_FULL_HOUSE: return 12;
    case CAT_QUADS: return 20;
    case CAT_STRAIGHT_FLUSH: return score_v0(score) == 14 ? 50 : 30;
    default: return 0;
  }
}

inline int bot_royalty(int32_t score) {
  switch (score_category(score)) {
    case CAT_STRAIGHT: return 2;
    case CAT_FLUSH: return 4;
    case CAT_FULL_HOUSE: return 6;
    case CAT_QUADS: return 10;
    case CAT_STRAIGHT_FLUSH: return score_v0(score) == 14 ? 25 : 15;
    default: return 0;
  }
}

inline bool qualifies_fl_top(int32_t top_score) {
  int cat = score_category(top_score);
  int v0 = score_v0(top_score);
  return cat == CAT_TRIPS || (cat == CAT_ONE_PAIR && v0 >= 12);
}

inline int get_fl_entry_cards(int32_t top_score, bool progressive = true) {
  if (!qualifies_fl_top(top_score)) return 0;
  if (!progressive) return 14;
  int cat = score_category(top_score);
  if (cat == CAT_TRIPS) return 17;
  int v0 = score_v0(top_score);
  if (v0 == 14) return 16;
  if (v0 == 13) return 15;
  return 14;
}

inline bool stays_fl_check(int32_t top_score, int32_t bot_score) {
  return score_category(top_score) == CAT_TRIPS || score_category(bot_score) >= CAT_QUADS;
}

struct Board {
  Card top[3]{};
  Card mid[5]{};
  Card bot[5]{};
  uint8_t top_len = 0;
  uint8_t mid_len = 0;
  uint8_t bot_len = 0;

  int total_cards() const { return top_len + mid_len + bot_len; }
  void push(uint8_t row, Card c) {
    if (row == 0) top[top_len++] = c;
    else if (row == 1) mid[mid_len++] = c;
    else bot[bot_len++] = c;
  }
  void pop(uint8_t row) {
    if (row == 0) --top_len;
    else if (row == 1) --mid_len;
    else --bot_len;
  }
};

struct BoardEval {
  int32_t top_score = 0;
  int32_t mid_score = 0;
  int32_t bot_score = 0;
  int top_roy = 0;
  int mid_roy = 0;
  int bot_roy = 0;
  int total_roy = 0;
  bool fouled = false;
  bool qualifies_fl = false;
  int fl_entry_cards = 0;
  bool stays_fl = false;
};

inline BoardEval evaluate_board(const Board& b, bool progressive = true) {
  BoardEval ev;
  ev.top_score = eval3(b.top[0], b.top[1], b.top[2]);
  ev.mid_score = eval5(b.mid[0], b.mid[1], b.mid[2], b.mid[3], b.mid[4]);
  ev.bot_score = eval5(b.bot[0], b.bot[1], b.bot[2], b.bot[3], b.bot[4]);
  ev.fouled = (ev.bot_score < ev.mid_score) || (ev.mid_score < ev.top_score);
  if (!ev.fouled) {
    ev.top_roy = top_royalty(ev.top_score);
    ev.mid_roy = mid_royalty(ev.mid_score);
    ev.bot_roy = bot_royalty(ev.bot_score);
    ev.total_roy = ev.top_roy + ev.mid_roy + ev.bot_roy;
    ev.qualifies_fl = qualifies_fl_top(ev.top_score);
    ev.fl_entry_cards = get_fl_entry_cards(ev.top_score, progressive);
    ev.stays_fl = stays_fl_check(ev.top_score, ev.bot_score);
  }
  return ev;
}

inline int score_showdown_pair(const BoardEval& p0, const BoardEval& p1) {
  if (p0.fouled && p1.fouled) return 0;
  if (p0.fouled) return -6 - p1.total_roy;
  if (p1.fouled) return 6 + p0.total_roy;
  int r_t = (p0.top_score > p1.top_score) ? 1 : (p0.top_score < p1.top_score ? -1 : 0);
  int r_m = (p0.mid_score > p1.mid_score) ? 1 : (p0.mid_score < p1.mid_score ? -1 : 0);
  int r_b = (p0.bot_score > p1.bot_score) ? 1 : (p0.bot_score < p1.bot_score ? -1 : 0);
  int lines = r_t + r_m + r_b;
  int scoop = (lines == 3) ? 3 : (lines == -3 ? -3 : 0);
  return lines + scoop + (p0.total_roy - p1.total_roy);
}

struct Move {
  Card cards[5]{};
  uint8_t rows[5]{};
  uint8_t place_count = 0;
  Card discard = -1;
};

inline void apply_move(Board& b, const Move& m) {
  for (uint8_t i = 0; i < m.place_count; ++i) b.push(m.rows[i], m.cards[i]);
}
inline void undo_move(Board& b, const Move& m) {
  for (int i = static_cast<int>(m.place_count) - 1; i >= 0; --i) b.pop(m.rows[i]);
}

// Fast SplitMix64 + xoshiro128+ PRNG
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed = 1337) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
  inline uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  inline int next_int(int bound) {
    return static_cast<int>((next_u64() >> 32) * static_cast<uint64_t>(bound) >> 32);
  }
  inline double next_f64() {
    return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
  }
};

template <typename Vec>
inline void shuffle_in_place(Vec& v, int len, Rng& rng) {
  for (int i = len - 1; i > 0; --i) {
    int j = rng.next_int(i + 1);
    std::swap(v[i], v[j]);
  }
}

struct LiveDeck {
  int ranks[13]{};
  int suits[4]{};
  uint64_t unseen_mask = 0; // bit c = 1 if unseen
  int unseen_count = 0;

  void rebuild_from_seen(uint64_t seen_mask) {
    std::memset(ranks, 0, sizeof(ranks));
    std::memset(suits, 0, sizeof(suits));
    unseen_mask = (~seen_mask) & ((1ULL << 52) - 1);
    unseen_count = 0;
    uint64_t m = unseen_mask;
    while (m) {
      int c = __builtin_ctzll(m);
      ranks[c >> 2]++;
      suits[c & 3]++;
      unseen_count++;
      m &= m - 1;
    }
  }

  inline void consume(Card c) {
    uint64_t bit = 1ULL << c;
    if (unseen_mask & bit) {
      unseen_mask &= ~bit;
      ranks[c >> 2]--;
      suits[c & 3]--;
      unseen_count--;
    }
  }
};

inline double estimate_row_win_prob(int row, int32_t score, bool opp_in_fl) {
  int cat = score_category(score);
  int v0 = score_v0(score);
  int v1 = score_v1(score);
  double p = 0.5;
  if (row == 0) {
    if (cat == CAT_HIGH_CARD) {
      if (v0 == 14) p = 0.36 + std::max(0, v1 - 7) * 0.015;
      else if (v0 == 13) p = 0.24 + std::max(0, v1 - 6) * 0.012;
      else if (v0 == 12) p = 0.15 + std::max(0, v1 - 5) * 0.010;
      else p = 0.03 + std::max(0, v0 - 5) * 0.015;
    } else if (cat == CAT_ONE_PAIR) {
      if (v0 <= 5) p = 0.48 + (v0 - 2) * 0.035;
      else if (v0 <= 11) p = 0.63 + (v0 - 6) * 0.038;
      else p = 0.87 + (v0 - 12) * 0.035;
    } else {
      p = 0.985 + (v0 - 2) * 0.001;
    }
  } else if (row == 1) {
    switch (cat) {
      case CAT_HIGH_CARD: p = 0.015 + std::max(0, v0 - 8) * 0.006; break;
      case CAT_ONE_PAIR: p = 0.08 + (v0 - 2) * 0.026; break;
      case CAT_TWO_PAIR: p = 0.45 + (v0 - 3) * 0.025 + (v1 - 2) * 0.003; break;
      case CAT_TRIPS: p = 0.77 + (v0 - 2) * 0.009; break;
      case CAT_STRAIGHT: p = 0.895 + (v0 - 5) * 0.004; break;
      case CAT_FLUSH: p = 0.94 + (v0 - 7) * 0.004; break;
      case CAT_FULL_HOUSE: p = 0.978 + (v0 - 2) * 0.0012; break;
      case CAT_QUADS: p = 0.995 + (v0 - 2) * 0.0003; break;
      default: p = 0.9995; break;
    }
  } else {
    switch (cat) {
      case CAT_HIGH_CARD: p = 0.005; break;
      case CAT_ONE_PAIR: p = 0.025 + (v0 - 2) * 0.005; break;
      case CAT_TWO_PAIR: p = 0.11 + (v0 - 3) * 0.022 + (v1 - 2) * 0.003; break;
      case CAT_TRIPS: p = 0.39 + (v0 - 2) * 0.014; break;
      case CAT_STRAIGHT: p = 0.59 + (v0 - 5) * 0.014; break;
      case CAT_FLUSH: p = 0.75 + (v0 - 7) * 0.015; break;
      case CAT_FULL_HOUSE: p = 0.88 + (v0 - 2) * 0.008; break;
      case CAT_QUADS: p = 0.985 + (v0 - 2) * 0.0008; break;
      default: p = 0.9985; break;
    }
  }
  p = std::clamp(p, 0.001, 0.9999);
  return opp_in_fl ? std::pow(p, 1.35) : p;
}

// Exact Category-Bounded Branch-and-Bound Fantasyland Solver (13..17 cards)
inline Board solve_fantasyland(const Card* cards, int n, bool opp_in_fl = false,
                               int num_opponents = 1, bool progressive = true) {
  const double stay_ev = 8.7 * num_opponents;
  const double max_scoop = 3.0 * num_opponents;

  constexpr int MAX5 = 6188;
  constexpr int MAX3 = 680;
  std::array<int32_t, MAX5> mask5{}, score5{};
  std::array<uint8_t, MAX5> cat5{}, bot_stay{};
  std::array<double, MAX5> bot_base{}, mid_base{}, p_bot{}, p_mid{};
  std::array<uint8_t, MAX5> c5a{}, c5b{}, c5c{}, c5d{}, c5e{};
  double max_mid_by_cat[9];
  std::fill(std::begin(max_mid_by_cat), std::end(max_mid_by_cat), -1e9);

  int count5 = 0;
  for (int i0 = 0; i0 < n - 4; ++i0) {
    int m0 = 1 << i0;
    for (int i1 = i0 + 1; i1 < n - 3; ++i1) {
      int m1 = m0 | (1 << i1);
      for (int i2 = i1 + 1; i2 < n - 2; ++i2) {
        int m2 = m1 | (1 << i2);
        for (int i3 = i2 + 1; i3 < n - 1; ++i3) {
          int m3 = m2 | (1 << i3);
          for (int i4 = i3 + 1; i4 < n; ++i4) {
            int32_t sc = eval5(cards[i0], cards[i1], cards[i2], cards[i3], cards[i4]);
            int cat = score_category(sc);
            double pb = estimate_row_win_prob(2, sc, opp_in_fl);
            double pm = estimate_row_win_prob(1, sc, opp_in_fl);
            double mb = (mid_royalty(sc) + (2.0 * pm - 1.0)) * num_opponents;
            mask5[count5] = m3 | (1 << i4);
            score5[count5] = sc;
            cat5[count5] = static_cast<uint8_t>(cat);
            bot_base[count5] = (bot_royalty(sc) + (2.0 * pb - 1.0)) * num_opponents;
            mid_base[count5] = mb;
            bot_stay[count5] = cat >= CAT_QUADS ? 1 : 0;
            p_bot[count5] = pb;
            p_mid[count5] = pm;
            c5a[count5] = i0; c5b[count5] = i1; c5c[count5] = i2;
            c5d[count5] = i3; c5e[count5] = i4;
            if (mb > max_mid_by_cat[cat]) max_mid_by_cat[cat] = mb;
            count5++;
          }
        }
      }
    }
  }
  for (int c = 1; c < 9; ++c) {
    if (max_mid_by_cat[c - 1] > max_mid_by_cat[c]) max_mid_by_cat[c] = max_mid_by_cat[c - 1];
  }

  std::array<int32_t, MAX3> mask3{}, score3{};
  std::array<double, MAX3> top_base{}, p_top{};
  std::array<uint8_t, MAX3> top_stay{}, c3a{}, c3b{}, c3c{};
  std::vector<int32_t> top_by_mask(1 << n, -1);
  double max_top_base_by_cat[9], max_top_stay_by_cat[9];
  std::fill(std::begin(max_top_base_by_cat), std::end(max_top_base_by_cat), -1e9);
  std::fill(std::begin(max_top_stay_by_cat), std::end(max_top_stay_by_cat), -1e9);

  int count3 = 0;
  for (int i0 = 0; i0 < n - 2; ++i0) {
    int m0 = 1 << i0;
    for (int i1 = i0 + 1; i1 < n - 1; ++i1) {
      int m1 = m0 | (1 << i1);
      for (int i2 = i1 + 1; i2 < n; ++i2) {
        int32_t sc = eval3(cards[i0], cards[i1], cards[i2]);
        int cat = score_category(sc);
        double pt = estimate_row_win_prob(0, sc, opp_in_fl);
        double tb = (top_royalty(sc) + (2.0 * pt - 1.0)) * num_opponents;
        uint8_t st = (cat == CAT_TRIPS) ? 1 : 0;
        int m = m1 | (1 << i2);
        mask3[count3] = m;
        score3[count3] = sc;
        top_base[count3] = tb;
        top_stay[count3] = st;
        p_top[count3] = pt;
        c3a[count3] = i0; c3b[count3] = i1; c3c[count3] = i2;
        top_by_mask[m] = count3;
        if (tb > max_top_base_by_cat[cat]) max_top_base_by_cat[cat] = tb;
        double tws = tb + (st ? stay_ev : 0.0);
        if (tws > max_top_stay_by_cat[cat]) max_top_stay_by_cat[cat] = tws;
        count3++;
      }
    }
  }
  for (int c = 1; c < 9; ++c) {
    if (max_top_base_by_cat[c - 1] > max_top_base_by_cat[c])
      max_top_base_by_cat[c] = max_top_base_by_cat[c - 1];
    if (max_top_stay_by_cat[c - 1] > max_top_stay_by_cat[c])
      max_top_stay_by_cat[c] = max_top_stay_by_cat[c - 1];
  }

  std::vector<double> bot_upper(count5);
  std::vector<int> bot_order(count5), mid_order(count5);
  for (int i = 0; i < count5; ++i) {
    bot_order[i] = i;
    mid_order[i] = i;
    int bc = cat5[i];
    double top_cap = bot_stay[i] ? (stay_ev + max_top_base_by_cat[bc]) : max_top_stay_by_cat[bc];
    bot_upper[i] = bot_base[i] + max_mid_by_cat[bc] + top_cap + max_scoop;
  }
  std::sort(bot_order.begin(), bot_order.end(), [&](int a, int b) {
    return bot_upper[a] > bot_upper[b];
  });
  std::sort(mid_order.begin(), mid_order.end(), [&](int a, int b) {
    return mid_base[a] > mid_base[b];
  });

  const int full_mask = (1 << n) - 1;
  const int rem_count = n - 10;
  int rem_bits[7]{};
  int best_b = -1, best_m = -1, best_t = -1;
  double best_total = -1e9;

  for (int bi = 0; bi < count5; ++bi) {
    int b = bot_order[bi];
    if (bot_upper[b] <= best_total) break;

    int bm = mask5[b];
    int32_t b_score = score5[b];
    int bc = cat5[b];
    double b_base = bot_base[b];
    uint8_t b_stay = bot_stay[b];
    double pb = p_bot[b], qb = 1.0 - pb;
    double top_cap_b = b_stay ? (stay_ev + max_top_base_by_cat[bc]) : max_top_stay_by_cat[bc];
    double b_plus_top = b_base + top_cap_b + max_scoop;

    for (int mi = 0; mi < count5; ++mi) {
      int m = mid_order[mi];
      if (b_plus_top + mid_base[m] <= best_total) break;
      int32_t m_score = score5[m];
      if (b_score < m_score) continue;

      int mc = cat5[m];
      double top_cap_m = b_stay ? (stay_ev + max_top_base_by_cat[mc]) : max_top_stay_by_cat[mc];
      double bm_base = b_base + mid_base[m];
      if (bm_base + top_cap_m + max_scoop <= best_total) continue;

      int mm = mask5[m];
      if ((bm & mm) != 0) continue;

      int rem = full_mask ^ bm ^ mm;
      int r_idx = 0;
      while (rem) {
        int lsb = rem & -rem;
        rem_bits[r_idx++] = lsb;
        rem ^= lsb;
      }

      double pm = p_mid[m], qm = 1.0 - pm;
      double pbm = pb * pm, qbm = qb * qm;

      for (int i = 0; i < rem_count - 2; ++i) {
        int ri = rem_bits[i];
        for (int j = i + 1; j < rem_count - 1; ++j) {
          int rij = ri | rem_bits[j];
          for (int k = j + 1; k < rem_count; ++k) {
            int t = top_by_mask[rij | rem_bits[k]];
            if (m_score < score3[t]) continue;
            double stay_b = (b_stay || top_stay[t]) ? stay_ev : 0.0;
            double pt = p_top[t];
            double scoop_ev = max_scoop * (pbm * pt - qbm * (1.0 - pt));
            double tot = bm_base + top_base[t] + stay_b + scoop_ev;
            if (tot > best_total) {
              best_total = tot;
              best_b = b; best_m = m; best_t = t;
            }
          }
        }
      }
    }
  }

  if (best_b < 0) {
    best_b = bot_order[0];
    for (int mi = 0; mi < count5; ++mi) {
      if ((mask5[best_b] & mask5[mid_order[mi]]) == 0) { best_m = mid_order[mi]; break; }
    }
    int rem = full_mask ^ mask5[best_b] ^ mask5[best_m];
    for (int t = 0; t < count3; ++t) {
      if ((mask3[t] & rem) == mask3[t]) { best_t = t; break; }
    }
  }

  Board out;
  out.bot[0] = cards[c5a[best_b]]; out.bot[1] = cards[c5b[best_b]];
  out.bot[2] = cards[c5c[best_b]]; out.bot[3] = cards[c5d[best_b]];
  out.bot[4] = cards[c5e[best_b]]; out.bot_len = 5;
  out.mid[0] = cards[c5a[best_m]]; out.mid[1] = cards[c5b[best_m]];
  out.mid[2] = cards[c5c[best_m]]; out.mid[3] = cards[c5d[best_m]];
  out.mid[4] = cards[c5e[best_m]]; out.mid_len = 5;
  out.top[0] = cards[c3a[best_t]]; out.top[1] = cards[c3b[best_t]];
  out.top[2] = cards[c3c[best_t]]; out.top_len = 3;
  (void)progressive;
  return out;
}

inline int generate_street1_moves(const Card* dealt, Move* out) {
  int count = 0;
  for (uint8_t r0 = 0; r0 < 3; ++r0) {
    int t0 = (r0 == 0);
    for (uint8_t r1 = 0; r1 < 3; ++r1) {
      int t1 = t0 + (r1 == 0);
      for (uint8_t r2 = 0; r2 < 3; ++r2) {
        int t2 = t1 + (r2 == 0);
        for (uint8_t r3 = 0; r3 < 3; ++r3) {
          int t3 = t2 + (r3 == 0);
          if (t3 > 3) continue;
          for (uint8_t r4 = 0; r4 < 3; ++r4) {
            if (t3 + (r4 == 0) > 3) continue;
            Move& m = out[count++];
            m.place_count = 5;
            m.discard = -1;
            m.cards[0] = dealt[0]; m.rows[0] = r0;
            m.cards[1] = dealt[1]; m.rows[1] = r1;
            m.cards[2] = dealt[2]; m.rows[2] = r2;
            m.cards[3] = dealt[3]; m.rows[3] = r3;
            m.cards[4] = dealt[4]; m.rows[4] = r4;
          }
        }
      }
    }
  }
  return count;
}

inline int generate_street2plus_moves(const Board& b, const Card* dealt, Move* out) {
  int open[3] = {3 - b.top_len, 5 - b.mid_len, 5 - b.bot_len};
  int count = 0;
  for (int d_idx = 0; d_idx < 3; ++d_idx) {
    Card disc = dealt[d_idx];
    Card c0 = dealt[d_idx == 0 ? 1 : 0];
    Card c1 = dealt[d_idx == 2 ? 1 : 2];
    for (uint8_t r0 = 0; r0 < 3; ++r0) {
      if (open[r0] < 1) continue;
      open[r0]--;
      for (uint8_t r1 = 0; r1 < 3; ++r1) {
        if (open[r1] < 1) continue;
        Move& m = out[count++];
        m.place_count = 2;
        m.discard = disc;
        m.cards[0] = c0; m.rows[0] = r0;
        m.cards[1] = c1; m.rows[1] = r1;
      }
      open[r0]++;
    }
  }
  return count;
}

// Fast heuristic evaluator for rollout policy & HeuristicOnly baseline
inline double prob_at_least_1(int outs, int unseen, double draws) {
  if (outs <= 0 || draws <= 0 || unseen <= 0) return 0.0;
  int d = std::min(unseen, static_cast<int>(draws));
  if (outs > unseen - d) return 1.0;
  double miss = 1.0;
  for (int i = 0; i < d; ++i) miss *= static_cast<double>(unseen - outs - i) / (unseen - i);
  return 1.0 - miss;
}

inline double prob_at_least_2(int outs, int unseen, double draws) {
  if (outs < 2 || draws < 2 || unseen < 2) return 0.0;
  int d = std::min(unseen, static_cast<int>(draws));
  if (outs > unseen - d + 1) return 1.0;
  double p0 = 1.0;
  for (int i = 0; i < d; ++i) p0 *= static_cast<double>(unseen - outs - i) / (unseen - i);
  double p1 = (static_cast<double>(d) * outs) / unseen;
  for (int i = 0; i < d - 1; ++i) p1 *= static_cast<double>(unseen - outs - i) / (unseen - 1 - i);
  return std::clamp(1.0 - p0 - p1, 0.0, 1.0);
}

inline double score_to_strength_cpp(int32_t score) {
  int cat = score_category(score);
  int v0 = score_v0(score);
  int v1 = score_v1(score);
  switch (cat) {
    case CAT_HIGH_CARD: return (v0 - 2) / 13.0 + (v1 - 2) / 180.0;
    case CAT_ONE_PAIR: return 1.2 + ((v0 - 2) / 12.0) * 1.45 + (v1 - 2) / 180.0;
    case CAT_TWO_PAIR: return 3.0 + ((v0 - 3) / 11.0) * 1.25 + (v1 - 2) / 120.0;
    case CAT_TRIPS: return 4.6 + ((v0 - 2) / 12.0) * 1.1;
    case CAT_STRAIGHT: return 6.0 + ((v0 - 5) / 9.0) * 0.85;
    case CAT_FLUSH: return 7.1 + ((v0 - 7) / 7.0) * 0.85;
    case CAT_FULL_HOUSE: return 8.3 + ((v0 - 2) / 12.0) * 1.1 + (v1 - 2) / 150.0;
    case CAT_QUADS: return 9.8 + ((v0 - 2) / 12.0) * 0.9;
    default: return 11.0 + ((v0 - 5) / 9.0) * 0.8;
  }
}

inline double get_fl_entry_value_cpp(int32_t top_score, bool progressive) {
  if (!qualifies_fl_top(top_score)) return 0.0;
  if (!progressive) return 9.5;
  int cat = score_category(top_score);
  if (cat == CAT_TRIPS) return 26.0;
  int v0 = score_v0(top_score);
  if (v0 == 14) return 21.0;
  if (v0 == 13) return 14.0;
  return 9.5;
}

struct RowSummaryCpp {
  bool complete = false;
  int32_t exact_score = 0;
  int min_made_cat = 0;
  int32_t min_made_score = 0;
  double strength = 0.0;
  double strength_floor = 0.0;
  double exp_royalty = 0.0;
  double exp_win_prob = 0.5;
  double exp_win_val = 0.0;
  double exp_stay_val = 0.0;
  double exp_fl_val = 0.0;
  int max_possible_cat = 8;
  double brick_penalty = 0.0;
};

inline RowSummaryCpp summarize_top_cpp(const Board& b, const LiveDeck& live,
                                       double eff_draws, bool progressive, bool opp_in_fl) {
  RowSummaryCpp out;
  int len = b.top_len;
  int unseen = live.unseen_count;
  if (len == 3) {
    int32_t sc = eval3(b.top[0], b.top[1], b.top[2]);
    double st = score_to_strength_cpp(sc);
    double p = estimate_row_win_prob(0, sc, opp_in_fl);
    int cat = score_category(sc);
    out.complete = true;
    out.exact_score = sc;
    out.min_made_cat = cat;
    out.min_made_score = sc;
    out.strength = st;
    out.strength_floor = st;
    out.exp_royalty = top_royalty(sc);
    out.exp_win_prob = p;
    out.exp_win_val = 2.0 * p - 1.0;
    out.exp_stay_val = (cat == CAT_TRIPS) ? 8.7 : 0.0;
    out.exp_fl_val = get_fl_entry_value_cpp(sc, progressive);
    out.max_possible_cat = cat;
    return out;
  }
  if (len == 2) {
    int r0 = (b.top[0] >> 2) + 2;
    int r1 = (b.top[1] >> 2) + 2;
    int hi = std::max(r0, r1), lo = std::min(r0, r1);
    if (hi == lo) {
      int32_t p_sc = (CAT_ONE_PAIR << 20) | (hi << 16);
      int outs_t = live.ranks[hi - 2];
      double pt = prob_at_least_1(outs_t, unseen, eff_draws);
      double p_win = estimate_row_win_prob(0, p_sc, opp_in_fl);
      double p_exp = std::min(0.99, p_win + pt * 0.25);
      double fl_p = get_fl_entry_value_cpp(p_sc, progressive);
      double fl_t = get_fl_entry_value_cpp((CAT_TRIPS << 20) | (hi << 16), progressive);
      out.min_made_cat = CAT_ONE_PAIR;
      out.min_made_score = p_sc;
      out.strength = score_to_strength_cpp(p_sc) + pt * 2.5;
      out.strength_floor = score_to_strength_cpp(p_sc);
      out.exp_royalty = (1.0 - pt) * top_royalty(p_sc) + pt * (hi + 8);
      out.exp_win_prob = p_exp;
      out.exp_win_val = 2.0 * p_exp - 1.0;
      out.exp_stay_val = pt * 8.7;
      out.exp_fl_val = fl_p > 0.0 ? (1.0 - pt) * fl_p + pt * fl_t : pt * fl_t;
      out.max_possible_cat = outs_t > 0 ? CAT_TRIPS : CAT_ONE_PAIR;
      return out;
    }
    double p_hi = prob_at_least_1(live.ranks[hi - 2], unseen, eff_draws);
    double p_lo = prob_at_least_1(live.ranks[lo - 2], unseen, eff_draws);
    int32_t sc_hi = (CAT_ONE_PAIR << 20) | (hi << 16) | (lo << 12);
    int32_t sc_lo = (CAT_ONE_PAIR << 20) | (lo << 16) | (hi << 12);
    int32_t hc_sc = (CAT_HIGH_CARD << 20) | (hi << 16) | (lo << 12);
    double base_s = score_to_strength_cpp(hc_sc);
    out.min_made_cat = CAT_HIGH_CARD;
    out.min_made_score = hc_sc;
    out.strength = (1.0 - std::min(0.9, p_hi + p_lo)) * base_s +
                   p_hi * score_to_strength_cpp(sc_hi) + p_lo * score_to_strength_cpp(sc_lo);
    out.strength_floor = base_s;
    out.exp_royalty = p_hi * top_royalty(sc_hi) + p_lo * top_royalty(sc_lo);
    out.exp_fl_val = p_hi * get_fl_entry_value_cpp(sc_hi, progressive) +
                     p_lo * get_fl_entry_value_cpp(sc_lo, progressive);
    double pw = std::min(0.92, estimate_row_win_prob(0, hc_sc, opp_in_fl) + p_hi * 0.42 + p_lo * 0.35);
    out.exp_win_prob = pw;
    out.exp_win_val = 2.0 * pw - 1.0;
    out.max_possible_cat = CAT_ONE_PAIR;
    out.brick_penalty = (hi < 10 ? 0.65 : 0.0) + (lo < 8 ? 0.35 : 0.0);
    return out;
  }
  if (len == 1) {
    int r = (b.top[0] >> 2) + 2;
    int outs = live.ranks[r - 2];
    double pp = prob_at_least_1(outs, unseen, eff_draws);
    double pt = prob_at_least_2(outs, unseen, eff_draws);
    int32_t p_sc = (CAT_ONE_PAIR << 20) | (r << 16) | (9 << 12);
    double base_s = 0.25 + ((r - 2) / 12.0) * 0.65;
    out.min_made_cat = CAT_HIGH_CARD;
    out.min_made_score = (CAT_HIGH_CARD << 20) | (r << 16);
    out.strength = base_s + pp * 1.1 + pt * 1.5;
    out.strength_floor = base_s;
    out.exp_royalty = pp * top_royalty(p_sc) + pt * (r + 8);
    out.exp_fl_val = pp * get_fl_entry_value_cpp(p_sc, progressive) +
                     pt * get_fl_entry_value_cpp((CAT_TRIPS << 20) | (r << 16), progressive);
    double pw = std::clamp((r >= 12 ? 0.56 : 0.45) + pp * 0.28, 0.05, 0.92);
    out.exp_win_prob = pw;
    out.exp_win_val = 2.0 * pw - 1.0;
    out.exp_stay_val = pt * 8.7;
    out.max_possible_cat = outs >= 2 ? CAT_TRIPS : CAT_ONE_PAIR;
    out.brick_penalty = r <= 5 ? 0.95 : (r <= 8 ? 0.35 : 0.0);
    return out;
  }
  out.strength = 0.75; out.strength_floor = 0.2; out.exp_royalty = 0.35;
  out.exp_win_prob = 0.48; out.exp_win_val = -0.04; out.exp_stay_val = 0.1;
  out.exp_fl_val = 0.55; out.max_possible_cat = CAT_TRIPS;
  return out;
}

inline RowSummaryCpp summarize_five_cpp(const Card* cards, int len, int row_id,
                                        const LiveDeck& live, double eff_draws, bool opp_in_fl) {
  RowSummaryCpp out;
  auto roy_fn = [row_id](int32_t sc) { return row_id == 1 ? mid_royalty(sc) : bot_royalty(sc); };
  if (len == 5) {
    int32_t sc = eval5(cards[0], cards[1], cards[2], cards[3], cards[4]);
    double st = score_to_strength_cpp(sc);
    double p = estimate_row_win_prob(row_id, sc, opp_in_fl);
    int cat = score_category(sc);
    out.complete = true; out.exact_score = sc;
    out.min_made_cat = cat; out.min_made_score = sc;
    out.strength = st; out.strength_floor = st;
    out.exp_royalty = roy_fn(sc);
    out.exp_win_prob = p; out.exp_win_val = 2.0 * p - 1.0;
    out.exp_stay_val = (row_id == 2 && cat >= CAT_QUADS) ? 8.7 : 0.0;
    out.max_possible_cat = cat;
    return out;
  }
  if (len == 0) {
    out.strength = row_id == 2 ? 3.8 : 2.6;
    out.strength_floor = 1.4;
    out.exp_royalty = row_id == 2 ? 0.65 : 0.45;
    out.max_possible_cat = CAT_STRAIGHT_FLUSH;
    return out;
  }

  int slots = 5 - len, unseen = live.unseen_count;
  double row_draws = std::min(static_cast<double>(unseen), eff_draws);
  int rank_cnt[13]{};
  int rank_mask = 0, max_r = 2, sec_r = 2;
  int flush_suit = cards[0] & 3;
  bool single_suited = true;
  for (int i = 0; i < len; ++i) {
    int ri = cards[i] >> 2, r = ri + 2;
    rank_cnt[ri]++;
    rank_mask |= (1 << ri);
    if ((cards[i] & 3) != flush_suit) single_suited = false;
    if (r >= max_r) { sec_r = max_r; max_r = r; }
    else if (r > sec_r) sec_r = r;
  }
  int quad_r = 0, trip_r = 0, pair_hi = 0, pair_lo = 0, singletons = 0;
  for (int ri = 12; ri >= 0; --ri) {
    if (rank_cnt[ri] == 4) quad_r = ri + 2;
    else if (rank_cnt[ri] == 3) trip_r = ri + 2;
    else if (rank_cnt[ri] == 2) { if (!pair_hi) pair_hi = ri + 2; else pair_lo = ri + 2; }
    else if (rank_cnt[ri] == 1) singletons++;
  }

  double p_flush = 0, p_str = 0, p_quads = 0, p_fh = 0, p_trips = 0, p_two = 0, p_pair = 0;
  int max_cat = CAT_HIGH_CARD;

  if (single_suited && live.suits[flush_suit] >= slots) {
    int so = live.suits[flush_suit];
    if (slots == 1) p_flush = prob_at_least_1(so, unseen, row_draws);
    else if (slots == 2) p_flush = prob_at_least_2(so, unseen, row_draws) * 0.92;
    else if (slots == 3) p_flush = std::clamp((so - 5) * 0.028, 0.05, 0.24) * std::min(1.0, row_draws / 6.0);
    else p_flush = 0.035;
    if (p_flush > 0.01) max_cat = CAT_FLUSH;
  }

  if (!quad_r && !trip_r && !pair_hi) {
    uint8_t seen_out[13]{};
    int outs1 = 0, combos2 = 0, conn3 = 0;
    for (int w = 0; w < 10; ++w) {
      int wm = STRAIGHT_MASKS[w];
      if ((rank_mask & ~wm) != 0) continue;
      int missing = wm & ~rank_mask;
      if (slots == 1) {
        int m_idx = __builtin_ctz(missing);
        if (!seen_out[m_idx] && live.ranks[m_idx] > 0) { seen_out[m_idx] = 1; outs1 += live.ranks[m_idx]; }
      } else if (slots == 2) {
        int lsb = missing & -missing;
        int m0 = __builtin_ctz(lsb), m1 = __builtin_ctz(missing ^ lsb);
        if (live.ranks[m0] > 0 && live.ranks[m1] > 0) combos2 += (live.ranks[m0] * live.ranks[m1]);
      } else if (slots == 3) conn3++;
    }
    if (slots == 1 && outs1 > 0) { p_str = prob_at_least_1(outs1, unseen, row_draws); max_cat = std::max(max_cat, CAT_STRAIGHT); }
    else if (slots == 2 && combos2 > 0) { p_str = std::min(0.32, (combos2 / 16.0) * 0.085) * std::min(1.0, row_draws / 5.5); max_cat = std::max(max_cat, CAT_STRAIGHT); }
    else if (slots == 3 && conn3 > 0) { p_str = std::min(0.11, conn3 * 0.032) * std::min(1.0, row_draws / 7.5); max_cat = std::max(max_cat, CAT_STRAIGHT); }
  }

  out.min_made_cat = CAT_HIGH_CARD;
  out.min_made_score = (CAT_HIGH_CARD << 20) | (max_r << 16) | (len >= 2 ? (sec_r << 12) : 0);

  if (quad_r) {
    p_quads = 1.0; max_cat = CAT_QUADS; out.min_made_cat = CAT_QUADS;
    out.min_made_score = (CAT_QUADS << 20) | (quad_r << 16);
    out.strength = 9.8 + ((quad_r - 2) / 12.0) * 0.9; out.strength_floor = out.strength;
  } else if (trip_r) {
    out.min_made_cat = CAT_TRIPS; out.min_made_score = (CAT_TRIPS << 20) | (trip_r << 16);
    int qo = live.ranks[trip_r - 2];
    p_quads = slots >= 1 ? prob_at_least_1(qo, unseen, row_draws) : 0.0;
    int fho = 0;
    for (int ri = 0; ri < 13; ++ri) if (rank_cnt[ri] == 1) fho += live.ranks[ri];
    p_fh = (slots == 1 ? prob_at_least_1(fho, unseen, row_draws)
                       : std::min(0.45, prob_at_least_1(fho, unseen, row_draws) + 0.16 * std::min(1.0, row_draws / 4.0))) *
           (1.0 - p_quads);
    double wt = std::max(0.0, 1.0 - p_quads - p_fh);
    double bt = 4.6 + ((trip_r - 2) / 12.0) * 1.1;
    out.strength = wt * bt + p_fh * 8.6 + p_quads * 10.1;
    out.strength_floor = bt;
    max_cat = qo > 0 ? CAT_QUADS : CAT_FULL_HOUSE;
  } else if (pair_hi && pair_lo) {
    out.min_made_cat = CAT_TWO_PAIR;
    out.min_made_score = (CAT_TWO_PAIR << 20) | (pair_hi << 16) | (pair_lo << 12);
    int fho = live.ranks[pair_hi - 2] + live.ranks[pair_lo - 2];
    p_fh = prob_at_least_1(fho, unseen, row_draws);
    double b2 = 3.0 + ((pair_hi - 3) / 11.0) * 1.25 + (pair_lo - 2) / 120.0;
    out.strength = (1.0 - p_fh) * b2 + p_fh * 8.6;
    out.strength_floor = b2;
    max_cat = fho > 0 ? CAT_FULL_HOUSE : CAT_TWO_PAIR;
  } else if (pair_hi) {
    out.min_made_cat = CAT_ONE_PAIR;
    out.min_made_score = (CAT_ONE_PAIR << 20) | (pair_hi << 16);
    int to = live.ranks[pair_hi - 2], ko = 0;
    for (int ri = 0; ri < 13; ++ri) if (rank_cnt[ri] == 1) ko += live.ranks[ri];
    if (slots == 1) {
      p_trips = prob_at_least_1(to, unseen, row_draws);
      p_two = prob_at_least_1(ko, unseen, row_draws) * (1.0 - p_trips);
    } else if (slots == 2) {
      p_trips = prob_at_least_1(to, unseen, row_draws);
      p_fh = prob_at_least_2(to, unseen, row_draws) * 0.45 + p_trips * 0.14;
      p_two = std::min(0.62, prob_at_least_1(ko, unseen, row_draws) * 0.85 + 0.12) * (1.0 - p_trips);
    } else {
      p_trips = prob_at_least_1(to, unseen, row_draws);
      p_two = std::min(0.72, prob_at_least_1(ko, unseen, row_draws) + 0.18) * (1.0 - p_trips);
      p_fh = p_trips * 0.24;
    }
    double wfh = std::min(1.0, p_fh), wt = std::max(0.0, p_trips - wfh);
    double w2 = std::max(0.0, std::min(1.0 - wfh - wt, p_two));
    double wp = std::max(0.0, 1.0 - wfh - wt - w2);
    double bp = 1.2 + ((pair_hi - 2) / 12.0) * 1.45;
    out.strength = wp * bp + w2 * (bp + 1.85) + wt * (bp + 3.45) + wfh * 8.6;
    out.strength_floor = bp;
    max_cat = std::max(max_cat, slots >= 2 ? CAT_FULL_HOUSE : (to > 0 ? CAT_TRIPS : (ko > 0 ? CAT_TWO_PAIR : CAT_ONE_PAIR)));
  } else {
    int po = 0;
    for (int ri = 0; ri < 13; ++ri) if (rank_cnt[ri] == 1) po += live.ranks[ri];
    double r1 = prob_at_least_1(po, unseen, row_draws);
    double r2 = slots >= 2 ? std::min(0.42, prob_at_least_2(po, unseen, row_draws) * 0.65 + (slots >= 3 ? 0.14 : 0.04)) : 0.0;
    double r3 = slots >= 2 ? std::min(0.14, singletons * 0.035 * std::min(1.0, row_draws / 5.0)) : 0.0;
    double rem = 1.0;
    p_flush = std::min(rem, p_flush); rem *= (1.0 - p_flush);
    p_str *= rem; rem = std::max(0.0, rem - p_str);
    p_trips = r3 * rem; rem = std::max(0.0, rem - p_trips);
    p_two = r2 * rem; rem = std::max(0.0, rem - p_two);
    p_pair = r1 * rem;
    double ph = std::max(0.0, rem - p_pair);
    double hb = (max_r - 2) / 13.0 + (sec_r - 2) / 180.0;
    out.strength = ph * hb + p_pair * (1.55 + hb * 0.5) + p_two * 3.55 + p_trips * 5.0 + p_str * 6.3 + p_flush * 7.4;
    out.strength_floor = hb;
    if (slots >= 2) max_cat = std::max(max_cat, CAT_TWO_PAIR);
    else if (max_cat == CAT_HIGH_CARD && po > 0) max_cat = CAT_ONE_PAIR;
    if (row_id == 2 && len >= 2 && p_flush < 0.05 && p_str < 0.05) {
      double lps = max_r <= 9 ? 1.15 : (max_r <= 11 ? 0.6 : 0.25);
      out.brick_penalty = (len - 1) * lps * (slots <= 2 ? 1.25 : 0.75);
    }
  }

  out.exp_royalty = row_id == 1
                        ? (p_trips * 2.0 + p_str * 4.0 + p_flush * 8.0 + p_fh * 12.0 + p_quads * 20.0)
                        : (p_str * 2.0 + p_flush * 4.0 + p_fh * 6.0 + p_quads * 10.0);
  double ref = row_id == 1 ? 2.8 : 4.2, sl = row_id == 1 ? 0.78 : 0.65;
  double aw = 1.0 / (1.0 + std::exp(-sl * (out.strength - ref)));
  if (opp_in_fl) aw = std::pow(aw, 1.35);
  out.exp_win_prob = aw;
  out.exp_win_prob = aw;
  out.exp_win_val = 2.0 * aw - 1.0;
  out.exp_stay_val = row_id == 2 ? p_quads * 8.7 : 0.0;
  out.max_possible_cat = max_cat;
  return out;
}

inline double evaluate_partial_board_cpp(const Board& b, const LiveDeck& live, int streets_left,
                                         bool progressive, const Board* opp_b, bool opp_in_fl) {
  double eff_draws = std::max(0.0, streets_left * 2.75);
  auto top_s = summarize_top_cpp(b, live, eff_draws, progressive, opp_in_fl);
  auto mid_s = summarize_five_cpp(b.mid, b.mid_len, 1, live, eff_draws, opp_in_fl);
  auto bot_s = summarize_five_cpp(b.bot, b.bot_len, 2, live, eff_draws, opp_in_fl);

  if (top_s.complete && mid_s.complete && mid_s.exact_score < top_s.exact_score) return -120.0;
  if (mid_s.complete && bot_s.complete && bot_s.exact_score < mid_s.exact_score) return -120.0;
  if (top_s.complete && bot_s.complete && bot_s.exact_score < top_s.exact_score) return -120.0;
  if (bot_s.complete && mid_s.min_made_score > bot_s.exact_score) return -120.0;
  if (mid_s.complete && top_s.min_made_score > mid_s.exact_score) return -120.0;
  if (bot_s.complete && top_s.min_made_score > bot_s.exact_score) return -120.0;
  if (top_s.min_made_cat > mid_s.max_possible_cat) return -115.0;
  if (mid_s.min_made_cat > bot_s.max_possible_cat) return -115.0;
  if (top_s.min_made_cat > bot_s.max_possible_cat) return -115.0;

  int ts = 3 - b.top_len, ms = 5 - b.mid_len, bs = 5 - b.bot_len;
  double p_ftm = 0.0, p_fmb = 0.0;
  if (!top_s.complete || !mid_s.complete) {
    double gap = mid_s.strength - top_s.strength;
    double sc = 0.75 + 0.30 * (ms + ts);
    p_ftm = 1.0 / (1.0 + std::exp((gap / sc) * 2.8));
    if (top_s.complete && score_category(top_s.exact_score) >= CAT_ONE_PAIR && mid_s.strength_floor < top_s.strength) {
      p_ftm = std::max(p_ftm, 1.0 / (1.0 + std::exp((mid_s.strength - top_s.strength) * 1.9)));
    }
    if (ms <= 1 && gap < 0) p_ftm = std::max(p_ftm, 0.72);
  }
  if (!mid_s.complete || !bot_s.complete) {
    double gap = bot_s.strength - mid_s.strength;
    double sc = 0.78 + 0.32 * (bs + ms);
    p_fmb = 1.0 / (1.0 + std::exp((gap / sc) * 2.8));
    if (mid_s.complete && score_category(mid_s.exact_score) >= CAT_TWO_PAIR && bot_s.strength_floor < mid_s.strength) {
      p_fmb = std::max(p_fmb, 1.0 / (1.0 + std::exp((bot_s.strength - mid_s.strength) * 1.85)));
    }
    if (bs <= 1 && gap < 0) p_fmb = std::max(p_fmb, 0.72);
  }
  double p_foul = std::min(0.98, 1.0 - (1.0 - p_ftm) * (1.0 - p_fmb));

  double opp_roy = opp_in_fl ? 7.5 : 2.2;
  bool opp_fouled = false;
  double opp_adj = 0.0;
  if (opp_b && !opp_in_fl && opp_b->total_cards() == 13) {
    auto oev = evaluate_board(*opp_b, progressive);
    if (oev.fouled) { opp_fouled = true; opp_roy = 0.0; }
    else {
      opp_roy = oev.total_roy;
      if (top_s.complete) opp_adj += (top_s.exact_score > oev.top_score ? 0.55 : (top_s.exact_score < oev.top_score ? -0.55 : 0.0));
      if (mid_s.complete) opp_adj += (mid_s.exact_score > oev.mid_score ? 0.65 : (mid_s.exact_score < oev.mid_score ? -0.65 : 0.0));
      if (bot_s.complete) opp_adj += (bot_s.exact_score > oev.bot_score ? 0.65 : (bot_s.exact_score < oev.bot_score ? -0.65 : 0.0));
    }
  }

  double own_roy = top_s.exp_royalty + mid_s.exp_royalty + bot_s.exp_royalty;
  double tot_fl = top_s.exp_fl_val + bot_s.exp_stay_val;
  double scoop = (top_s.complete && mid_s.complete && bot_s.complete && (!opp_b || opp_b->top_len == 0))
                     ? 3.0 * (top_s.exp_win_prob * mid_s.exp_win_prob * bot_s.exp_win_prob -
                              (1.0 - top_s.exp_win_prob) * (1.0 - mid_s.exp_win_prob) * (1.0 - bot_s.exp_win_prob))
                     : 0.0;
  double line_ev = top_s.exp_win_val + mid_s.exp_win_val + bot_s.exp_win_val + scoop;

  if (opp_fouled) {
    return (1.0 - p_foul) * (6.0 + own_roy + tot_fl) - p_foul * 2.0 -
           (top_s.brick_penalty + bot_s.brick_penalty) * 0.4;
  }
  double stake = 6.0 + own_roy + opp_roy + tot_fl * 0.5;
  double raw = (1.0 - p_foul) * (own_roy + tot_fl + line_ev + opp_adj) - p_foul * stake;
  double shape = (b.bot_len >= b.mid_len ? 0.15 : -0.10) - top_s.brick_penalty - bot_s.brick_penalty * 0.85;
  return raw + shape;
}

inline Move fast_select_move_cpp(Board& b, const Card* dealt, int street, const LiveDeck& live,
                                 bool progressive, const Board* opp_b, bool opp_in_fl) {
  Move moves[232];
  int count = (street == 1) ? generate_street1_moves(dealt, moves)
                            : generate_street2plus_moves(b, dealt, moves);
  if (count == 1) return moves[0];
  int best_i = 0;
  double best_v = -1e9;
  int s_left = std::max(0, 5 - street);
  for (int i = 0; i < count; ++i) {
    apply_move(b, moves[i]);
    double v = evaluate_partial_board_cpp(b, live, s_left, progressive, opp_b, opp_in_fl);
    undo_move(b, moves[i]);
    if (v > best_v) { best_v = v; best_i = i; }
  }
  return moves[best_i];
}

} // namespace aofc
