#pragma once

#include "ofc_engine.hpp"
#include <algorithm>
#include <array>
#include <cstring>

namespace aofc {

constexpr int FEATURE_DIM = 352;
constexpr int DENSE_DIM = FEATURE_DIM - 208; // 144

struct OpponentObsCpp {
  int player_index = 0;
  Board board{};
  bool in_fl = false;
  int fl_card_count = 0;
  int street = 0;
};

struct BotObsCpp {
  int num_players = 2;
  bool progressive = true;
  int player_index = 0;
  Board my_board{};
  std::array<Card, 12> my_discards{};
  int my_discards_len = 0;
  bool my_in_fl = false;
  std::array<OpponentObsCpp, 2> opponents{};
  int num_opponents = 1;
  int street = 1;
  std::array<Card, 17> dealt{};
  int dealt_len = 0;
  bool is_last_to_act = false;
  int button = 1;
};

struct RowStats {
  bool complete = false;
  int32_t exact_score = 0;
  int min_made_cat = 0;
  int32_t min_made_score = 0;
  double strength = 0.0;
  int royalty = 0;
  int max_possible_cat = 8;
  int made_cat = 0;
  int max_same_suit = 0;
  bool single_suited = false;
  int straight_live = 0;
  float fl_or_stay_flag = 0.0f;
  int pair_hi = 0;
  int trip_r = 0;
  int quad_r = 0;
  int pair_improve_outs = 0;
  int live_flush_outs = 0;
  int live_fl_top_outs = 0;
};

inline RowStats compute_row_stats(const Card* cards, int len, int row_id,
                                  const int* live_ranks, const int* live_suits,
                                  float* out, int offset, bool write_to_out) {
  RowStats st;
  const bool is_top = (row_id == 0);
  const int cap = is_top ? 3 : 5;
  const bool complete = (len == cap);
  st.complete = complete;

  if (len == 0) {
    if (write_to_out) {
      for (int i = 0; i < 10; ++i) out[offset + i] = 0.0f;
    }
    st.max_possible_cat = is_top ? CAT_TRIPS : 8;
    return st;
  }

  int rank_cnt[13]{};
  int suit_cnt[4]{};
  int rank_mask = 0;
  int max_rank = 2;
  int sec_rank = 2;
  int flush_suit = cards[0] & 3;

  for (int i = 0; i < len; ++i) {
    int c = cards[i];
    int ri = c >> 2;
    int s = c & 3;
    int r = ri + 2;
    rank_cnt[ri]++;
    suit_cnt[s]++;
    rank_mask |= (1 << ri);
    if (r >= max_rank) {
      sec_rank = max_rank;
      max_rank = r;
    } else if (r > sec_rank) {
      sec_rank = r;
    }
  }

  int max_same_suit = 0;
  for (int s = 0; s < 4; ++s) {
    if (suit_cnt[s] > max_same_suit) max_same_suit = suit_cnt[s];
  }
  bool single_suited = (max_same_suit == len);

  int quad_r = 0, trip_r = 0, pair_hi = 0, pair_lo = 0, distinct_ranks = 0;
  for (int ri = 12; ri >= 0; --ri) {
    int cnt = rank_cnt[ri];
    if (cnt > 0) distinct_ranks++;
    if (cnt == 4) quad_r = ri + 2;
    else if (cnt == 3) trip_r = ri + 2;
    else if (cnt == 2) {
      if (pair_hi == 0) pair_hi = ri + 2;
      else pair_lo = ri + 2;
    }
  }

  int32_t exact_score = 0;
  int made_cat = CAT_HIGH_CARD;
  int min_made_cat = CAT_HIGH_CARD;
  int32_t min_made_score =
      (CAT_HIGH_CARD << 20) | (max_rank << 16) | (len >= 2 ? (sec_rank << 12) : 0);
  double strength = 0.0;
  int royalty = 0;
  int max_possible_cat = is_top ? CAT_TRIPS : 8;

  if (quad_r > 0) {
    min_made_cat = CAT_QUADS;
    min_made_score = (CAT_QUADS << 20) | (quad_r << 16);
  } else if (trip_r > 0) {
    min_made_cat = CAT_TRIPS;
    min_made_score = (CAT_TRIPS << 20) | (trip_r << 16);
  } else if (pair_hi > 0 && pair_lo > 0) {
    min_made_cat = CAT_TWO_PAIR;
    min_made_score = (CAT_TWO_PAIR << 20) | (pair_hi << 16) | (pair_lo << 12);
  } else if (pair_hi > 0) {
    min_made_cat = CAT_ONE_PAIR;
    min_made_score = (CAT_ONE_PAIR << 20) | (pair_hi << 16);
  }

  if (complete) {
    exact_score = is_top ? eval3(cards[0], cards[1], cards[2])
                         : eval5(cards[0], cards[1], cards[2], cards[3], cards[4]);
    made_cat = score_category(exact_score);
    min_made_cat = made_cat;
    min_made_score = exact_score;
    max_possible_cat = made_cat;
    strength = score_to_strength_cpp(exact_score);
    royalty = is_top ? top_royalty(exact_score)
                     : (row_id == 1 ? mid_royalty(exact_score) : bot_royalty(exact_score));
  } else {
    made_cat = min_made_cat;
    if (quad_r > 0) {
      strength = 9.8 + ((quad_r - 2) / 12.0) * 0.9;
    } else if (trip_r > 0) {
      strength = 4.6 + ((trip_r - 2) / 12.0) * 1.1;
    } else if (pair_hi > 0 && pair_lo > 0) {
      strength = 3.0 + ((pair_hi - 3) / 11.0) * 1.25 + (pair_lo - 2) / 120.0;
    } else if (pair_hi > 0) {
      strength = 1.2 + ((pair_hi - 2) / 12.0) * 1.45;
    } else {
      strength = (max_rank - 2) / 13.0 + (len >= 2 ? (sec_rank - 2) / 180.0 : 0.0);
    }

    int slots = cap - len;
    if (is_top) {
      if (len == 2) {
        max_possible_cat = (pair_hi > 0 && live_ranks[pair_hi - 2] > 0) ? CAT_TRIPS : CAT_ONE_PAIR;
      } else {
        max_possible_cat = (live_ranks[max_rank - 2] >= 2) ? CAT_TRIPS : CAT_ONE_PAIR;
      }
    } else {
      if (quad_r > 0) {
        max_possible_cat = CAT_QUADS;
      } else if (trip_r > 0) {
        max_possible_cat = (live_ranks[trip_r - 2] > 0) ? CAT_QUADS : CAT_FULL_HOUSE;
      } else if (pair_hi > 0 && pair_lo > 0) {
        max_possible_cat =
            (live_ranks[pair_hi - 2] + live_ranks[pair_lo - 2] > 0) ? CAT_FULL_HOUSE : CAT_TWO_PAIR;
      } else if (pair_hi > 0) {
        if (slots >= 2) max_possible_cat = CAT_FULL_HOUSE;
        else max_possible_cat = (live_ranks[pair_hi - 2] > 0) ? CAT_TRIPS : CAT_TWO_PAIR;
      } else {
        int best_cat = slots >= 2 ? CAT_TWO_PAIR : CAT_ONE_PAIR;
        if (single_suited && live_suits[flush_suit] >= slots) best_cat = CAT_FLUSH;
        if (slots <= 2) {
          for (int w = 0; w < 10; ++w) {
            int wm = STRAIGHT_MASKS[w];
            if ((rank_mask & ~wm) != 0) continue;
            int missing = wm & ~rank_mask;
            bool ok = true;
            for (int ri = 0; ri < 13; ++ri) {
              if ((missing & (1 << ri)) != 0 && live_ranks[ri] <= 0) { ok = false; break; }
            }
            if (ok && best_cat < CAT_STRAIGHT) best_cat = CAT_STRAIGHT;
          }
        } else {
          best_cat = std::max(best_cat, CAT_FULL_HOUSE);
        }
        max_possible_cat = best_cat;
      }
    }
  }

  int straight_live = 0;
  if (!is_top && min_made_cat == CAT_HIGH_CARD) {
    for (int w = 0; w < 10; ++w) {
      int wm = STRAIGHT_MASKS[w];
      if ((rank_mask & ~wm) != 0) continue;
      int missing = wm & ~rank_mask;
      bool ok = true;
      for (int ri = 0; ri < 13; ++ri) {
        if ((missing & (1 << ri)) != 0 && live_ranks[ri] <= 0) { ok = false; break; }
      }
      if (ok) straight_live++;
    }
  }

  float fl_or_stay = 0.0f;
  if (row_id == 0) {
    fl_or_stay = complete ? (qualifies_fl_top(exact_score) ? 1.0f : 0.0f)
                          : ((len == 2 && pair_hi >= 12) ? 1.0f : 0.0f);
  } else if (row_id == 1) {
    fl_or_stay = made_cat >= CAT_TRIPS ? 1.0f : 0.0f;
  } else {
    fl_or_stay =
        (made_cat >= CAT_STRAIGHT || (single_suited && len >= 3 && live_suits[flush_suit] >= 5 - len))
            ? 1.0f
            : 0.0f;
  }

  int pair_improve_outs = 0;
  if (!complete && quad_r == 0) {
    if (trip_r > 0) {
      pair_improve_outs = live_ranks[trip_r - 2];
    } else if (pair_hi > 0 && pair_lo > 0) {
      pair_improve_outs = live_ranks[pair_hi - 2] + live_ranks[pair_lo - 2];
    } else if (pair_hi > 0) {
      pair_improve_outs = live_ranks[pair_hi - 2];
    } else {
      for (int ri = 0; ri < 13; ++ri) {
        if (rank_cnt[ri] == 1) pair_improve_outs += live_ranks[ri];
      }
    }
  }

  int live_flush_outs = 0;
  if (!is_top && !complete && len >= 2 && single_suited && live_suits[flush_suit] >= (cap - len)) {
    live_flush_outs = live_suits[flush_suit];
  }

  int live_fl_top_outs = 0;
  if (is_top && !complete) {
    if (pair_hi >= 12) {
      live_fl_top_outs = live_ranks[pair_hi - 2];
    } else if (pair_hi == 0) {
      for (int ri = 10; ri < 13; ++ri) {
        if (rank_cnt[ri] == 1) live_fl_top_outs += live_ranks[ri];
      }
    }
  }

  if (write_to_out) {
    out[offset + 0] = complete ? 1.0f : 0.0f;
    out[offset + 1] = static_cast<float>(strength / 12.0);
    out[offset + 2] = static_cast<float>(made_cat) / 8.0f;
    out[offset + 3] = static_cast<float>(max_same_suit) / 5.0f;
    out[offset + 4] = single_suited ? 1.0f : 0.0f;
    out[offset + 5] = static_cast<float>(distinct_ranks) / 5.0f;
    out[offset + 6] = static_cast<float>(straight_live) / 10.0f;
    out[offset + 7] = static_cast<float>(max_rank) / 14.0f;
    out[offset + 8] = static_cast<float>(royalty) / 25.0f;
    out[offset + 9] = fl_or_stay;
  }

  st.exact_score = exact_score;
  st.min_made_cat = min_made_cat;
  st.min_made_score = min_made_score;
  st.strength = strength;
  st.royalty = royalty;
  st.max_possible_cat = max_possible_cat;
  st.made_cat = made_cat;
  st.max_same_suit = max_same_suit;
  st.single_suited = single_suited;
  st.straight_live = straight_live;
  st.fl_or_stay_flag = fl_or_stay;
  st.pair_hi = pair_hi;
  st.trip_r = trip_r;
  st.quad_r = quad_r;
  st.pair_improve_outs = pair_improve_outs;
  st.live_flush_outs = live_flush_outs;
  st.live_fl_top_outs = live_fl_top_outs;
  return st;
}

struct ObsFeatureCache {
  int live_ranks[13]{};
  int live_suits[4]{};
  float dead_and_live[69]{}; // [156..224]
  float tail[29]{};          // [258..286]
  bool opp_active[2]{};
  RowStats opp_top[2]{};
  RowStats opp_mid[2]{};
  RowStats opp_bot[2]{};
  float opp_extra[2][22]{};  // [304 + slot*24 .. +21]
};

inline ObsFeatureCache build_obs_feature_cache(const BotObsCpp& obs) {
  ObsFeatureCache cache;
  uint8_t seen[52]{};

  for (int i = 0; i < obs.my_board.top_len; ++i) seen[obs.my_board.top[i]] = 1;
  for (int i = 0; i < obs.my_board.mid_len; ++i) seen[obs.my_board.mid[i]] = 1;
  for (int i = 0; i < obs.my_board.bot_len; ++i) seen[obs.my_board.bot[i]] = 1;
  for (int i = 0; i < obs.my_discards_len; ++i) seen[obs.my_discards[i]] = 1;
  for (int i = 0; i < obs.dealt_len; ++i) seen[obs.dealt[i]] = 1;
  for (int o = 0; o < obs.num_opponents; ++o) {
    const auto& opp = obs.opponents[o];
    if (!opp.in_fl) {
      for (int i = 0; i < opp.board.top_len; ++i) seen[opp.board.top[i]] = 1;
      for (int i = 0; i < opp.board.mid_len; ++i) seen[opp.board.mid[i]] = 1;
      for (int i = 0; i < opp.board.bot_len; ++i) seen[opp.board.bot[i]] = 1;
    }
  }

  for (int c = 0; c < 52; ++c) {
    if (seen[c]) {
      cache.dead_and_live[c] = 1.0f;
    } else {
      cache.live_ranks[c >> 2]++;
      cache.live_suits[c & 3]++;
    }
  }

  for (int r = 0; r < 13; ++r) {
    cache.dead_and_live[52 + r] = static_cast<float>(cache.live_ranks[r]) / 4.0f;
  }
  for (int s = 0; s < 4; ++s) {
    cache.dead_and_live[65 + s] = static_cast<float>(cache.live_suits[s]) / 13.0f;
  }

  const float max_streets = 5.0f;
  int opp_in_fl_count = 0;
  for (int o = 0; o < obs.num_opponents; ++o) {
    if (obs.opponents[o].in_fl) opp_in_fl_count++;
  }

  cache.tail[0] = static_cast<float>(obs.street) / max_streets;
  cache.tail[1] = std::max(0.0f, max_streets - obs.street) / max_streets;
  cache.tail[2] = (obs.button == obs.player_index) ? 1.0f : 0.0f;
  cache.tail[3] = obs.is_last_to_act ? 1.0f : 0.0f;
  cache.tail[4] = (obs.num_players == 3) ? 1.0f : 0.0f;
  cache.tail[5] = obs.progressive ? 1.0f : 0.0f;
  cache.tail[6] = static_cast<float>(opp_in_fl_count) / 2.0f;

  float dummy_out[10]{};
  for (int slot = 0; slot < 2; ++slot) {
    int base = 7 + slot * 11;
    if (slot >= obs.num_opponents) continue;
    const auto& opp = obs.opponents[slot];
    cache.tail[base + 0] = 1.0f;
    cache.tail[base + 1] = opp.in_fl ? 1.0f : 0.0f;
    cache.tail[base + 2] = opp.in_fl ? (static_cast<float>(opp.fl_card_count) / 17.0f) : 0.0f;

    if (!opp.in_fl) {
      cache.tail[base + 3] = static_cast<float>(opp.board.top_len) / 3.0f;
      cache.tail[base + 4] = static_cast<float>(opp.board.mid_len) / 5.0f;
      cache.tail[base + 5] = static_cast<float>(opp.board.bot_len) / 5.0f;

      auto ot = compute_row_stats(opp.board.top, opp.board.top_len, 0, cache.live_ranks, cache.live_suits, dummy_out, 0, false);
      auto om = compute_row_stats(opp.board.mid, opp.board.mid_len, 1, cache.live_ranks, cache.live_suits, dummy_out, 0, false);
      auto ob = compute_row_stats(opp.board.bot, opp.board.bot_len, 2, cache.live_ranks, cache.live_suits, dummy_out, 0, false);

      cache.tail[base + 6] = static_cast<float>(ot.strength / 12.0);
      cache.tail[base + 7] = static_cast<float>(om.strength / 12.0);
      cache.tail[base + 8] = static_cast<float>(ob.strength / 12.0);
      cache.tail[base + 9] = static_cast<float>(ot.royalty + om.royalty + ob.royalty) / 25.0f;

      bool opp_fouled = (ot.complete && om.complete && om.exact_score < ot.exact_score) ||
                        (om.complete && ob.complete && ob.exact_score < om.exact_score) ||
                        (ot.complete && ob.complete && ob.exact_score < ot.exact_score);
      cache.tail[base + 10] = opp_fouled ? 1.0f : 0.0f;

      cache.opp_active[slot] = true;
      cache.opp_top[slot] = ot;
      cache.opp_mid[slot] = om;
      cache.opp_bot[slot] = ob;

      auto& ex = cache.opp_extra[slot];
      ex[0] = ot.complete ? 1.0f : 0.0f;
      ex[1] = static_cast<float>(ot.made_cat) / 8.0f;
      ex[2] = static_cast<float>(ot.max_same_suit) / 5.0f;
      ex[3] = ot.single_suited ? 1.0f : 0.0f;
      ex[4] = static_cast<float>(ot.royalty) / 25.0f;
      ex[5] = ot.fl_or_stay_flag;
      ex[6] = static_cast<float>(ot.live_fl_top_outs) / 6.0f;

      ex[7] = om.complete ? 1.0f : 0.0f;
      ex[8] = static_cast<float>(om.made_cat) / 8.0f;
      ex[9] = static_cast<float>(om.max_same_suit) / 5.0f;
      ex[10] = om.single_suited ? 1.0f : 0.0f;
      ex[11] = static_cast<float>(om.straight_live) / 10.0f;
      ex[12] = static_cast<float>(om.royalty) / 25.0f;
      ex[13] = static_cast<float>(om.live_flush_outs) / 11.0f;

      ex[14] = ob.complete ? 1.0f : 0.0f;
      ex[15] = static_cast<float>(ob.made_cat) / 8.0f;
      ex[16] = static_cast<float>(ob.max_same_suit) / 5.0f;
      ex[17] = ob.single_suited ? 1.0f : 0.0f;
      ex[18] = static_cast<float>(ob.straight_live) / 10.0f;
      ex[19] = static_cast<float>(ob.royalty) / 25.0f;
      ex[20] = static_cast<float>(ob.live_flush_outs) / 11.0f;

      ex[21] = static_cast<float>(
          std::clamp((std::max(0.0, ot.strength - om.strength) +
                      std::max(0.0, om.strength - ob.strength)) / 12.0,
                     0.0, 1.0));
    }
  }
  return cache;
}

inline void encode_afterstate_cached(const ObsFeatureCache& cache, const Board& cand_board, float* out) {
  std::memset(out, 0, sizeof(float) * 156);
  for (int i = 0; i < cand_board.top_len; ++i) out[cand_board.top[i]] = 1.0f;
  for (int i = 0; i < cand_board.mid_len; ++i) out[52 + cand_board.mid[i]] = 1.0f;
  for (int i = 0; i < cand_board.bot_len; ++i) out[104 + cand_board.bot[i]] = 1.0f;

  std::memcpy(out + 156, cache.dead_and_live, sizeof(float) * 69);

  out[225] = static_cast<float>(cand_board.top_len) / 3.0f;
  out[226] = static_cast<float>(cand_board.mid_len) / 5.0f;
  out[227] = static_cast<float>(cand_board.bot_len) / 5.0f;

  auto top_s = compute_row_stats(cand_board.top, cand_board.top_len, 0, cache.live_ranks, cache.live_suits, out, 228, true);
  auto mid_s = compute_row_stats(cand_board.mid, cand_board.mid_len, 1, cache.live_ranks, cache.live_suits, out, 238, true);
  auto bot_s = compute_row_stats(cand_board.bot, cand_board.bot_len, 2, cache.live_ranks, cache.live_suits, out, 248, true);

  std::memcpy(out + 258, cache.tail, sizeof(float) * 29);

  bool hard_foul =
      (top_s.complete && mid_s.complete && mid_s.exact_score < top_s.exact_score) ||
      (mid_s.complete && bot_s.complete && bot_s.exact_score < mid_s.exact_score) ||
      (top_s.complete && bot_s.complete && bot_s.exact_score < top_s.exact_score) ||
      (bot_s.complete && mid_s.min_made_score > bot_s.exact_score) ||
      (mid_s.complete && top_s.min_made_score > mid_s.exact_score) ||
      (bot_s.complete && top_s.min_made_score > bot_s.exact_score) ||
      (top_s.min_made_cat > mid_s.max_possible_cat) ||
      (mid_s.min_made_cat > bot_s.max_possible_cat) ||
      (top_s.min_made_cat > bot_s.max_possible_cat);

  out[287] = hard_foul ? 1.0f : 0.0f;

  // Extended tactical & matchup features [288..351]
  out[288] = static_cast<float>(top_s.pair_improve_outs) / 9.0f;
  out[289] = static_cast<float>(mid_s.pair_improve_outs) / 12.0f;
  out[290] = static_cast<float>(bot_s.pair_improve_outs) / 12.0f;
  out[291] = static_cast<float>(mid_s.live_flush_outs) / 11.0f;
  out[292] = static_cast<float>(bot_s.live_flush_outs) / 11.0f;
  out[293] = static_cast<float>(top_s.live_fl_top_outs) / 6.0f;
  out[294] = static_cast<float>((mid_s.strength - top_s.strength) / 12.0);
  out[295] = static_cast<float>((bot_s.strength - mid_s.strength) / 12.0);
  out[296] = static_cast<float>(mid_s.min_made_cat - top_s.min_made_cat) / 8.0f;
  out[297] = static_cast<float>(bot_s.min_made_cat - mid_s.min_made_cat) / 8.0f;
  out[298] = (top_s.min_made_score > mid_s.min_made_score && !mid_s.complete) ? 1.0f : 0.0f;
  out[299] = (mid_s.min_made_score > bot_s.min_made_score && !bot_s.complete) ? 1.0f : 0.0f;
  out[300] = static_cast<float>(top_s.royalty + mid_s.royalty + bot_s.royalty) / 30.0f;
  out[301] = static_cast<float>(13 - (cand_board.top_len + cand_board.mid_len + cand_board.bot_len)) / 13.0f;
  out[302] = static_cast<float>(top_s.pair_hi > 0 ? top_s.pair_hi : top_s.trip_r) / 14.0f;
  out[303] = static_cast<float>(mid_s.pair_hi > 0 ? mid_s.pair_hi : (mid_s.trip_r > 0 ? mid_s.trip_r : mid_s.quad_r)) / 14.0f;

  for (int slot = 0; slot < 2; ++slot) {
    int base = 304 + slot * 24;
    if (!cache.opp_active[slot]) {
      std::memset(out + base, 0, sizeof(float) * 24);
      continue;
    }
    std::memcpy(out + base, cache.opp_extra[slot], sizeof(float) * 22);
    out[base + 22] = static_cast<float>(
        ((top_s.strength - cache.opp_top[slot].strength) +
         (mid_s.strength - cache.opp_mid[slot].strength) +
         (bot_s.strength - cache.opp_bot[slot].strength)) / 24.0);
    int locked_diff = 0;
    if (top_s.complete && cache.opp_top[slot].complete) {
      locked_diff += (top_s.exact_score > cache.opp_top[slot].exact_score ? 1
                      : (top_s.exact_score < cache.opp_top[slot].exact_score ? -1 : 0));
    }
    if (mid_s.complete && cache.opp_mid[slot].complete) {
      locked_diff += (mid_s.exact_score > cache.opp_mid[slot].exact_score ? 1
                      : (mid_s.exact_score < cache.opp_mid[slot].exact_score ? -1 : 0));
    }
    if (bot_s.complete && cache.opp_bot[slot].complete) {
      locked_diff += (bot_s.exact_score > cache.opp_bot[slot].exact_score ? 1
                      : (bot_s.exact_score < cache.opp_bot[slot].exact_score ? -1 : 0));
    }
    out[base + 23] = static_cast<float>(locked_diff) / 3.0f;
  }
}

inline void encode_afterstate(const BotObsCpp& obs, const Board& cand_board, float* out) {
  ObsFeatureCache cache = build_obs_feature_cache(obs);
  encode_afterstate_cached(cache, cand_board, out);
}

} // namespace aofc
