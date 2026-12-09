#pragma once

#include "features.hpp"
#include "nn_infer.hpp"
#include "ofc_engine.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>

namespace aofc {

enum class BotMode {
  Heuristic,
  V1MCTS,
  AlphaOFC,
};

enum class SearchMode {
  Rollout,
  Expectimax,
  Hybrid,
  RolloutSH,
  NeuralSH,
  Leaf1Ply,
};

struct SimOutcome {
  double payoff = 0.0;
  double foul_prob = 0.0;
  double fl_prob = 0.0;
  double royalties = 0.0;
};

inline double nn_prior_score_cpp(const NNOutput& nn, bool hard_foul) {
  double nn_ev = hard_foul ? std::min(static_cast<double>(nn.ev), -18.0)
                           : static_cast<double>(nn.ev);
  return static_cast<double>(nn.policy_logit) * 1.0 + nn_ev * 0.22 - (hard_foul ? 30.0 : 0.0);
}

struct NNPickResult {
  Move move{};
  NNOutput nn{};
  bool hard_foul = false;
};

inline double get_fl_bonus_cpp(const BoardEval& ev, bool was_in_fl,
                               bool progressive, int num_opponents) {
  if (ev.fouled) return 0.0;
  if (was_in_fl) return ev.stays_fl ? 8.7 * num_opponents : 0.0;
  if (!ev.qualifies_fl) return 0.0;
  return get_fl_entry_value_cpp(ev.top_score, progressive) * num_opponents;
}

inline double score_multi_terminal_cpp(const BoardEval* evals, const bool* was_in_fl,
                                       int n, int my_idx, bool progressive) {
  double total = 0.0;
  for (int i = 0; i < n; ++i) {
    if (i == my_idx) continue;
    total += score_showdown_pair(evals[my_idx], evals[i]);
    total -= get_fl_bonus_cpp(evals[i], was_in_fl[i], progressive, 1);
  }
  total += get_fl_bonus_cpp(evals[my_idx], was_in_fl[my_idx], progressive, n - 1);
  return total;
}

inline SimOutcome score_multi_outcome_cpp(const BoardEval* evals, const bool* was_in_fl,
                                          int n, int my_idx, bool progressive) {
  SimOutcome out;
  out.payoff = score_multi_terminal_cpp(evals, was_in_fl, n, my_idx, progressive);
  const auto& me = evals[my_idx];
  out.foul_prob = me.fouled ? 1.0 : 0.0;
  out.fl_prob = (was_in_fl[my_idx] ? me.stays_fl : me.qualifies_fl) ? 1.0 : 0.0;
  out.royalties = static_cast<double>(me.total_roy);
  return out;
}

inline uint64_t collect_seen_mask(const BotObsCpp& obs) {
  uint64_t seen = 0;
  for (int i = 0; i < obs.my_board.top_len; ++i) seen |= (1ULL << obs.my_board.top[i]);
  for (int i = 0; i < obs.my_board.mid_len; ++i) seen |= (1ULL << obs.my_board.mid[i]);
  for (int i = 0; i < obs.my_board.bot_len; ++i) seen |= (1ULL << obs.my_board.bot[i]);
  for (int i = 0; i < obs.my_discards_len; ++i) seen |= (1ULL << obs.my_discards[i]);
  for (int i = 0; i < obs.dealt_len; ++i) seen |= (1ULL << obs.dealt[i]);
  for (int o = 0; o < obs.num_opponents; ++o) {
    const auto& opp = obs.opponents[o];
    if (!opp.in_fl) {
      for (int i = 0; i < opp.board.top_len; ++i) seen |= (1ULL << opp.board.top[i]);
      for (int i = 0; i < opp.board.mid_len; ++i) seen |= (1ULL << opp.board.mid[i]);
      for (int i = 0; i < opp.board.bot_len; ++i) seen |= (1ULL << opp.board.bot[i]);
    }
  }
  return seen;
}

inline Move best_final_response_cpp(Board& b, const Card* dealt, int seat_idx,
                                    BoardEval* evals, const bool* in_fl,
                                    int n, bool progressive,
                                    BoardEval& out_eval, double& out_payoff) {
  Move moves[12];
  int cnt = generate_street2plus_moves(b, dealt, moves);
  int best_i = 0;
  double best_p = -1e9;
  BoardEval best_ev;
  for (int i = 0; i < cnt; ++i) {
    apply_move(b, moves[i]);
    BoardEval ev = evaluate_board(b, progressive);
    undo_move(b, moves[i]);
    evals[seat_idx] = ev;
    double p = score_multi_terminal_cpp(evals, in_fl, n, seat_idx, progressive);
    if (p > best_p) {
      best_p = p;
      best_i = i;
      best_ev = ev;
    }
  }
  evals[seat_idx] = best_ev;
  out_eval = best_ev;
  out_payoff = best_p;
  return moves[best_i];
}

struct SearchCand {
  Move move{};
  float features[FEATURE_DIM]{};
  double prior_score = 0.0;
  double prior = 0.0;
  double nn_ev = 0.0;
  int visits = 0;
  double sum_ev = 0.0;
  double sum_foul = 0.0;
  double sum_fl = 0.0;
  double completed_pi = 0.0;
};

struct SearchDecision {
  Move chosen{};
  int chosen_idx = 0;
  std::vector<SearchCand> cands;
  int total_sims = 0;
};

inline SimOutcome simulate_rollout_outcome_cpp(const BotObsCpp& obs, const Move& cand_move,
                                               const Card* sampled_deck, const LiveDeck& base_live,
                                               const BoardEval* opp_fl_evals) {
  const int n = obs.num_players;
  const int my_idx = obs.player_index;
  Board boards[3]{};
  int streets[3]{};
  bool in_fl[3]{};
  bool has_eval[3]{};
  BoardEval evals[3]{};

  boards[my_idx] = obs.my_board;
  apply_move(boards[my_idx], cand_move);
  streets[my_idx] = obs.street;

  for (int o = 0; o < obs.num_opponents; ++o) {
    const auto& opp = obs.opponents[o];
    int seat = opp.player_index;
    in_fl[seat] = opp.in_fl;
    if (opp.in_fl) {
      evals[seat] = opp_fl_evals[o];
      has_eval[seat] = true;
      streets[seat] = 5;
    } else {
      boards[seat] = opp.board;
      streets[seat] = opp.street;
    }
  }

  LiveDeck live = base_live;
  int dpos = 0;
  int last_actor = my_idx;

  while (true) {
    int next_seat = -1;
    for (int off = 1; off <= n; ++off) {
      int c = (last_actor + off) % n;
      if (!in_fl[c] && boards[c].total_cards() < 13) {
        next_seat = c;
        break;
      }
    }
    if (next_seat < 0) break;

    int st = ++streets[next_seat];
    int deal_n = (st == 1) ? 5 : 3;
    const Card* dealt = sampled_deck + dpos;
    dpos += deal_n;
    for (int i = 0; i < deal_n; ++i) live.consume(dealt[i]);

    bool others_done = true;
    for (int s = 0; s < n; ++s) {
      if (s != next_seat && !in_fl[s] && boards[s].total_cards() < 13) {
        others_done = false;
        break;
      }
    }

    if (st == 5 && others_done) {
      for (int s = 0; s < n; ++s) {
        if (s != next_seat && !has_eval[s]) {
          evals[s] = evaluate_board(boards[s], obs.progressive);
          has_eval[s] = true;
        }
      }
      BoardEval ev_dummy;
      double p_dummy;
      Move best_m = best_final_response_cpp(boards[next_seat], dealt, next_seat,
                                            evals, in_fl, n, obs.progressive,
                                            ev_dummy, p_dummy);
      apply_move(boards[next_seat], best_m);
      has_eval[next_seat] = true;
      break;
    }

    int primary_opp = (next_seat + 1) % n;
    const Board* opp_vis = in_fl[primary_opp] ? nullptr : &boards[primary_opp];
    Move m = fast_select_move_cpp(boards[next_seat], dealt, st, live, obs.progressive,
                                  opp_vis, in_fl[primary_opp]);
    apply_move(boards[next_seat], m);
    if (boards[next_seat].total_cards() == 13) {
      evals[next_seat] = evaluate_board(boards[next_seat], obs.progressive);
      has_eval[next_seat] = true;
    }
    last_actor = next_seat;
  }

  for (int s = 0; s < n; ++s) {
    if (!has_eval[s]) evals[s] = evaluate_board(boards[s], obs.progressive);
  }
  return score_multi_outcome_cpp(evals, in_fl, n, my_idx, obs.progressive);
}

inline double simulate_rollout_cpp(const BotObsCpp& obs, const Move& cand_move,
                                   const Card* sampled_deck, const LiveDeck& base_live,
                                   const BoardEval* opp_fl_evals) {
  return simulate_rollout_outcome_cpp(obs, cand_move, sampled_deck, base_live, opp_fl_evals).payoff;
}

inline void sample_dirichlet(int k, double alpha, double* out, Rng& rng) {
  double sum = 0.0;
  // Gamma(alpha, 1) via simple Boost/Marsaglia or for alpha=0.3: Johnk's/power transform.
  // For alpha < 1: Gamma(alpha) = Gamma(alpha + 1) * U^(1/alpha).
  for (int i = 0; i < k; ++i) {
    // Marsaglia-Tsang for alpha + 1 = 1.3
    double a1 = alpha + 1.0;
    double d = a1 - 1.0 / 3.0;
    double c = 1.0 / std::sqrt(9.0 * d);
    double g = 0.0;
    while (true) {
      double u1 = std::max(1e-12, rng.next_f64());
      double u2 = rng.next_f64();
      double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530718 * u2);
      double v = 1.0 + c * z;
      if (v <= 0.0) continue;
      v = v * v * v;
      double u = rng.next_f64();
      if (u < 1.0 - 0.0331 * (z * z) * (z * z) ||
          std::log(u) < 0.5 * z * z + d * (1.0 - v + std::log(v))) {
        g = d * v;
        break;
      }
    }
    double u_pow = std::pow(std::max(1e-12, rng.next_f64()), 1.0 / alpha);
    out[i] = g * u_pow;
    sum += out[i];
  }
  if (sum > 0.0) {
    for (int i = 0; i < k; ++i) out[i] /= sum;
  } else {
    for (int i = 0; i < k; ++i) out[i] = 1.0 / k;
  }
}

inline NNPickResult nn_pick_move_batch_cpp(const BotObsCpp& obs, const AlphaOFCModel& model,
                                            const LiveDeck& live, int max_cands = 0) {
  Move moves[232];
  int cnt = (obs.street == 1)
                ? generate_street1_moves(obs.dealt.data(), moves)
                : generate_street2plus_moves(obs.my_board, obs.dealt.data(), moves);
  ObsFeatureCache cache = build_obs_feature_cache(obs);
  Board b = obs.my_board;

  if (cnt == 1) {
    float feat1[FEATURE_DIM];
    apply_move(b, moves[0]);
    encode_afterstate_cached(cache, b, feat1);
    NNOutput nn = model.forward(feat1);
    undo_move(b, moves[0]);
    return NNPickResult{moves[0], nn, feat1[287] > 0.5f};
  }

  int eval_indices[232];
  int eval_cnt = 0;

  if (obs.street == 1) {
    double h_scores[232];
    int order[232];
    int top_lens[232];
    bool bot_s2[232];
    const Board* primary_vis = obs.opponents[0].in_fl ? nullptr : &obs.opponents[0].board;
    for (int i = 0; i < cnt; ++i) {
      apply_move(b, moves[i]);
      h_scores[i] = evaluate_partial_board_cpp(b, live, 4, obs.progressive,
                                               primary_vis, obs.opponents[0].in_fl);
      top_lens[i] = b.top_len;
      bool bs = false;
      if (b.bot_len >= 2) {
        int sc[4]{};
        for (int j = 0; j < b.bot_len; ++j) {
          if (++sc[b.bot[j] & 3] >= 2) bs = true;
        }
      }
      bot_s2[i] = bs;
      order[i] = i;
      undo_move(b, moves[i]);
    }
    std::sort(order, order + cnt, [&](int a, int b_i) { return h_scores[a] > h_scores[b_i]; });

    int cap = (max_cands > 0 && max_cands < 12) ? max_cands : 12;
    bool has_t[4]{};
    bool has_bs = false;
    int top_keep = std::min(cnt, std::max(4, cap - 4));
    for (int i = 0; i < top_keep; ++i) {
      int idx = order[i];
      eval_indices[eval_cnt++] = idx;
      has_t[std::min(3, top_lens[idx])] = true;
      if (bot_s2[idx]) has_bs = true;
    }
    for (int i = top_keep; i < cnt && eval_cnt < cap; ++i) {
      int idx = order[i];
      bool bs = bot_s2[idx];
      if (!has_t[std::min(3, top_lens[idx])] || (!has_bs && bs)) {
        eval_indices[eval_cnt++] = idx;
        has_t[std::min(3, top_lens[idx])] = true;
        if (bs) has_bs = true;
      }
    }
  } else if (max_cands <= 0 || cnt <= max_cands) {
    for (int i = 0; i < cnt; ++i) eval_indices[eval_cnt++] = i;
  } else {
    double h_scores[27];
    int order[27];
    bool special[27]{};
    int s_left = std::max(0, 5 - obs.street);
    const Board* primary_vis = obs.opponents[0].in_fl ? nullptr : &obs.opponents[0].board;
    for (int i = 0; i < cnt; ++i) {
      apply_move(b, moves[i]);
      h_scores[i] = evaluate_partial_board_cpp(b, live, s_left, obs.progressive,
                                               primary_vis, obs.opponents[0].in_fl);
      bool qq_top = false;
      if (b.top_len == 2 && obs.my_board.top_len < 2) {
        int r0 = b.top[0] >> 2;
        int r1 = b.top[1] >> 2;
        if (r0 == r1 && r0 >= 10) qq_top = true; // QQ+ on top
      } else if (b.top_len == 3 && obs.my_board.top_len < 3) {
        if (qualifies_fl_top(eval3(b.top[0], b.top[1], b.top[2]))) qq_top = true;
      }
      bool comp5 = false;
      if (b.mid_len == 5 && obs.my_board.mid_len < 5) {
        if (score_category(eval5(b.mid[0], b.mid[1], b.mid[2], b.mid[3], b.mid[4])) >= CAT_ONE_PAIR) {
          comp5 = true;
        }
      }
      if (b.bot_len == 5 && obs.my_board.bot_len < 5) {
        if (score_category(eval5(b.bot[0], b.bot[1], b.bot[2], b.bot[3], b.bot[4])) >= CAT_ONE_PAIR) {
          comp5 = true;
        }
      }
      special[i] = qq_top || comp5;
      order[i] = i;
      undo_move(b, moves[i]);
    }
    std::sort(order, order + cnt, [&](int a, int b_i) { return h_scores[a] > h_scores[b_i]; });
    int extra_special = 0;
    for (int i = 0; i < cnt; ++i) {
      int idx = order[i];
      if (i < max_cands) {
        eval_indices[eval_cnt++] = idx;
      } else if (special[idx] && extra_special < 2 && eval_cnt < 27) {
        eval_indices[eval_cnt++] = idx;
        extra_special++;
      }
    }
  }

  thread_local float tl_pick_feats[27 * FEATURE_DIM];
  NNOutput nn_outs[27];
  for (int e = 0; e < eval_cnt; ++e) {
    int idx = eval_indices[e];
    apply_move(b, moves[idx]);
    encode_afterstate_cached(cache, b, tl_pick_feats + static_cast<size_t>(e) * FEATURE_DIM);
    undo_move(b, moves[idx]);
  }
  model.forward_batch(tl_pick_feats, FEATURE_DIM, eval_cnt, nn_outs);

  NNPickResult best;
  double best_ps = -1e9;
  for (int e = 0; e < eval_cnt; ++e) {
    const float* feat = tl_pick_feats + static_cast<size_t>(e) * FEATURE_DIM;
    bool hf = feat[287] > 0.5f;
    double ps = nn_prior_score_cpp(nn_outs[e], hf);
    if (ps > best_ps) {
      best_ps = ps;
      best.move = moves[eval_indices[e]];
      best.nn = nn_outs[e];
      best.hard_foul = hf;
    }
  }
  return best;
}

inline NNPickResult nn_pick_move_cpp(const BotObsCpp& obs, const AlphaOFCModel& model,
                                     const LiveDeck& live, bool full_legal_eval) {
  return nn_pick_move_batch_cpp(obs, model, live, full_legal_eval ? 0 : 12);
}

inline NNPickResult nn_pick_move_topk_cpp(const BotObsCpp& obs, const AlphaOFCModel& model,
                                          const LiveDeck& live, int top_k = 5) {
  return nn_pick_move_batch_cpp(obs, model, live, top_k);
}

inline double simulate_neural_search_cpp(
    const BotObsCpp& obs, const Move& cand_move, const Card* sampled_deck,
    const LiveDeck& base_live, const BoardEval* opp_fl_evals,
    const AlphaOFCModel* model, SearchMode search_mode) {
  const int n = obs.num_players;
  const int my_idx = obs.player_index;
  Board boards[3]{};
  int streets[3]{};
  bool in_fl[3]{};
  int fl_cards[3]{};
  bool has_eval[3]{};
  BoardEval evals[3]{};
  Card discards[3][12]{};
  int disc_len[3]{};

  boards[my_idx] = obs.my_board;
  apply_move(boards[my_idx], cand_move);
  streets[my_idx] = obs.street;
  disc_len[my_idx] = obs.my_discards_len;
  if (obs.my_discards_len > 0) {
    std::memcpy(discards[my_idx], obs.my_discards.data(), obs.my_discards_len);
  }
  if (cand_move.discard >= 0 && disc_len[my_idx] < 12) {
    discards[my_idx][disc_len[my_idx]++] = cand_move.discard;
  }

  for (int o = 0; o < obs.num_opponents; ++o) {
    const auto& opp = obs.opponents[o];
    int seat = opp.player_index;
    in_fl[seat] = opp.in_fl;
    fl_cards[seat] = opp.fl_card_count;
    if (opp.in_fl) {
      evals[seat] = opp_fl_evals[o];
      has_eval[seat] = true;
      streets[seat] = 5;
    } else {
      boards[seat] = opp.board;
      streets[seat] = opp.street;
    }
  }

  auto make_step_obs = [&](int actor, int st, const Card* dealt, int deal_n) -> BotObsCpp {
    BotObsCpp step_obs;
    step_obs.num_players = n;
    step_obs.progressive = obs.progressive;
    step_obs.player_index = actor;
    step_obs.my_board = boards[actor];
    step_obs.my_discards_len = disc_len[actor];
    if (disc_len[actor] > 0) {
      std::memcpy(step_obs.my_discards.data(), discards[actor], disc_len[actor]);
    }
    step_obs.my_in_fl = false;
    step_obs.num_opponents = n - 1;
    step_obs.street = st;
    step_obs.dealt_len = deal_n;
    std::memcpy(step_obs.dealt.data(), dealt, deal_n);
    step_obs.button = obs.button;
    step_obs.is_last_to_act = true;
    for (int off = 1; off < n; ++off) {
      int opp_id = (actor + off) % n;
      auto& dst = step_obs.opponents[off - 1];
      dst.player_index = opp_id;
      dst.in_fl = in_fl[opp_id];
      dst.fl_card_count = fl_cards[opp_id];
      dst.street = streets[opp_id];
      if (!in_fl[opp_id]) {
        dst.board = boards[opp_id];
        if (dst.street < st) step_obs.is_last_to_act = false;
      }
    }
    return step_obs;
  };

  LiveDeck live = base_live;
  int dpos = 0;
  int last_actor = my_idx;
  bool hero_hybrid_done = false;
  double v_leaf_hybrid = 0.0;
  bool captured_s4_leaf = false;
  double v_s4_leaf = 0.0;

  while (true) {
    int next_seat = -1;
    for (int off = 1; off <= n; ++off) {
      int c = (last_actor + off) % n;
      if (!in_fl[c] && boards[c].total_cards() < 13) {
        next_seat = c;
        break;
      }
    }
    if (next_seat < 0) break;

    int st = ++streets[next_seat];
    int deal_n = (st == 1) ? 5 : 3;
    const Card* dealt = sampled_deck + dpos;
    dpos += deal_n;
    for (int i = 0; i < deal_n; ++i) live.consume(dealt[i]);

    bool others_done = true;
    for (int s = 0; s < n; ++s) {
      if (s != next_seat && !in_fl[s] && boards[s].total_cards() < 13) {
        others_done = false;
        break;
      }
    }

    if (st == 5 && others_done) {
      for (int s = 0; s < n; ++s) {
        if (s != next_seat && !has_eval[s]) {
          evals[s] = evaluate_board(boards[s], obs.progressive);
          has_eval[s] = true;
        }
      }
      BoardEval ev_dummy;
      double p_dummy;
      Move best_m = best_final_response_cpp(boards[next_seat], dealt, next_seat,
                                            evals, in_fl, n, obs.progressive,
                                            ev_dummy, p_dummy);
      apply_move(boards[next_seat], best_m);
      has_eval[next_seat] = true;
      break;
    }

    Move chosen{};
    if (search_mode == SearchMode::Hybrid) {
      if (next_seat == my_idx) {
        if (!hero_hybrid_done && obs.street <= 2) {
          BotObsCpp step_obs = make_step_obs(my_idx, st, dealt, deal_n);
          NNPickResult pick = nn_pick_move_topk_cpp(step_obs, *model, live, 5);
          v_leaf_hybrid = pick.hard_foul
                              ? std::min(static_cast<double>(pick.nn.ev), -18.0)
                              : static_cast<double>(pick.nn.ev);
          hero_hybrid_done = true;
          chosen = pick.move;
        } else if (!hero_hybrid_done && obs.street == 3 && !captured_s4_leaf) {
          BotObsCpp step_obs = make_step_obs(my_idx, st, dealt, deal_n);
          NNPickResult pick = nn_pick_move_topk_cpp(step_obs, *model, live, 5);
          v_s4_leaf = pick.hard_foul
                          ? std::min(static_cast<double>(pick.nn.ev), -18.0)
                          : static_cast<double>(pick.nn.ev);
          captured_s4_leaf = true;
          hero_hybrid_done = true;
          chosen = pick.move;
        } else {
          int primary_opp = (my_idx + 1) % n;
          const Board* opp_vis = in_fl[primary_opp] ? nullptr : &boards[primary_opp];
          chosen = fast_select_move_cpp(boards[my_idx], dealt, st, live, obs.progressive,
                                        opp_vis, in_fl[primary_opp]);
        }
      } else {
        int primary_opp = (next_seat + 1) % n;
        const Board* opp_vis = in_fl[primary_opp] ? nullptr : &boards[primary_opp];
        chosen = fast_select_move_cpp(boards[next_seat], dealt, st, live, obs.progressive,
                                      opp_vis, in_fl[primary_opp]);
      }
    } else if (next_seat == my_idx) {
      if (obs.street <= 2) {
        BotObsCpp step_obs = make_step_obs(my_idx, st, dealt, deal_n);
        NNPickResult pick = nn_pick_move_cpp(step_obs, *model, live, true);
        double v_leaf = pick.hard_foul
                            ? std::min(static_cast<double>(pick.nn.ev), -18.0)
                            : static_cast<double>(pick.nn.ev);
        return v_leaf;
      } else if (obs.street == 3 && !captured_s4_leaf) {
        BotObsCpp step_obs = make_step_obs(my_idx, st, dealt, deal_n);
        NNPickResult pick = nn_pick_move_cpp(step_obs, *model, live, true);
        v_s4_leaf = pick.hard_foul
                        ? std::min(static_cast<double>(pick.nn.ev), -18.0)
                        : static_cast<double>(pick.nn.ev);
        captured_s4_leaf = true;
        chosen = pick.move;
      } else {
        BotObsCpp step_obs = make_step_obs(my_idx, st, dealt, deal_n);
        chosen = nn_pick_move_cpp(step_obs, *model, live, true).move;
      }
    } else {
      if (model == nullptr) {
        int primary_opp = (next_seat + 1) % n;
        const Board* opp_vis = in_fl[primary_opp] ? nullptr : &boards[primary_opp];
        chosen = fast_select_move_cpp(boards[next_seat], dealt, st, live, obs.progressive,
                                      opp_vis, in_fl[primary_opp]);
      } else {
        BotObsCpp step_obs = make_step_obs(next_seat, st, dealt, deal_n);
        chosen = nn_pick_move_cpp(step_obs, *model, live, false).move;
      }
    }

    apply_move(boards[next_seat], chosen);
    if (chosen.discard >= 0 && disc_len[next_seat] < 12) {
      discards[next_seat][disc_len[next_seat]++] = chosen.discard;
    }
    if (boards[next_seat].total_cards() == 13) {
      evals[next_seat] = evaluate_board(boards[next_seat], obs.progressive);
      has_eval[next_seat] = true;
    }
    last_actor = next_seat;
  }

  for (int s = 0; s < n; ++s) {
    if (!has_eval[s]) evals[s] = evaluate_board(boards[s], obs.progressive);
  }
  double term = score_multi_terminal_cpp(evals, in_fl, n, my_idx, obs.progressive);
  if (search_mode == SearchMode::Hybrid) {
    if (obs.street <= 2 && hero_hybrid_done) {
      return 0.50 * v_leaf_hybrid + 0.50 * term;
    }
    if (obs.street == 3 && captured_s4_leaf) {
      return 0.40 * v_s4_leaf + 0.60 * term;
    }
    return term;
  }
  if (obs.street == 3 && captured_s4_leaf) {
    return 0.55 * term + 0.45 * v_s4_leaf;
  }
  return term;
}

inline SimOutcome simulate_neural_rollout_cpp(
    const BotObsCpp& obs, const Move& cand_move, const Card* sampled_deck,
    const LiveDeck& base_live, const BoardEval* opp_fl_evals,
    const AlphaOFCModel* model, bool opp_use_nn) {
  const int n = obs.num_players;
  const int my_idx = obs.player_index;
  Board boards[3]{};
  int streets[3]{};
  bool in_fl[3]{};
  int fl_cards[3]{};
  bool has_eval[3]{};
  BoardEval evals[3]{};
  Card discards[3][12]{};
  int disc_len[3]{};

  boards[my_idx] = obs.my_board;
  apply_move(boards[my_idx], cand_move);
  streets[my_idx] = obs.street;
  disc_len[my_idx] = obs.my_discards_len;
  if (obs.my_discards_len > 0) {
    std::memcpy(discards[my_idx], obs.my_discards.data(), obs.my_discards_len);
  }
  if (cand_move.discard >= 0 && disc_len[my_idx] < 12) {
    discards[my_idx][disc_len[my_idx]++] = cand_move.discard;
  }

  for (int o = 0; o < obs.num_opponents; ++o) {
    const auto& opp = obs.opponents[o];
    int seat = opp.player_index;
    in_fl[seat] = opp.in_fl;
    fl_cards[seat] = opp.fl_card_count;
    if (opp.in_fl) {
      evals[seat] = opp_fl_evals[o];
      has_eval[seat] = true;
      streets[seat] = 5;
    } else {
      boards[seat] = opp.board;
      streets[seat] = opp.street;
    }
  }

  auto make_step_obs = [&](int actor, int st, const Card* dealt, int deal_n) -> BotObsCpp {
    BotObsCpp step_obs;
    step_obs.num_players = n;
    step_obs.progressive = obs.progressive;
    step_obs.player_index = actor;
    step_obs.my_board = boards[actor];
    step_obs.my_discards_len = disc_len[actor];
    if (disc_len[actor] > 0) {
      std::memcpy(step_obs.my_discards.data(), discards[actor], disc_len[actor]);
    }
    step_obs.my_in_fl = false;
    step_obs.num_opponents = n - 1;
    step_obs.street = st;
    step_obs.dealt_len = deal_n;
    std::memcpy(step_obs.dealt.data(), dealt, deal_n);
    step_obs.button = obs.button;
    step_obs.is_last_to_act = true;
    for (int off = 1; off < n; ++off) {
      int opp_id = (actor + off) % n;
      auto& dst = step_obs.opponents[off - 1];
      dst.player_index = opp_id;
      dst.in_fl = in_fl[opp_id];
      dst.fl_card_count = fl_cards[opp_id];
      dst.street = streets[opp_id];
      if (!in_fl[opp_id]) {
        dst.board = boards[opp_id];
        if (dst.street < st) step_obs.is_last_to_act = false;
      }
    }
    return step_obs;
  };

  LiveDeck live = base_live;
  int dpos = 0;
  int last_actor = my_idx;

  while (true) {
    int next_seat = -1;
    for (int off = 1; off <= n; ++off) {
      int c = (last_actor + off) % n;
      if (!in_fl[c] && boards[c].total_cards() < 13) {
        next_seat = c;
        break;
      }
    }
    if (next_seat < 0) break;

    int st = ++streets[next_seat];
    int deal_n = (st == 1) ? 5 : 3;
    const Card* dealt = sampled_deck + dpos;
    dpos += deal_n;
    for (int i = 0; i < deal_n; ++i) live.consume(dealt[i]);

    bool others_done = true;
    for (int s = 0; s < n; ++s) {
      if (s != next_seat && !in_fl[s] && boards[s].total_cards() < 13) {
        others_done = false;
        break;
      }
    }

    if (st == 5 && others_done) {
      for (int s = 0; s < n; ++s) {
        if (s != next_seat && !has_eval[s]) {
          evals[s] = evaluate_board(boards[s], obs.progressive);
          has_eval[s] = true;
        }
      }
      BoardEval ev_dummy;
      double p_dummy;
      Move best_m = best_final_response_cpp(boards[next_seat], dealt, next_seat,
                                            evals, in_fl, n, obs.progressive,
                                            ev_dummy, p_dummy);
      apply_move(boards[next_seat], best_m);
      has_eval[next_seat] = true;
      break;
    }

    Move chosen{};
    if (next_seat == my_idx && model != nullptr) {
      BotObsCpp step_obs = make_step_obs(my_idx, st, dealt, deal_n);
      chosen = nn_pick_move_batch_cpp(step_obs, *model, live, 0).move;
    } else if (opp_use_nn && model != nullptr) {
      BotObsCpp step_obs = make_step_obs(next_seat, st, dealt, deal_n);
      chosen = nn_pick_move_batch_cpp(step_obs, *model, live, 8).move;
    } else {
      int primary_opp = (next_seat + 1) % n;
      const Board* opp_vis = in_fl[primary_opp] ? nullptr : &boards[primary_opp];
      chosen = fast_select_move_cpp(boards[next_seat], dealt, st, live, obs.progressive,
                                    opp_vis, in_fl[primary_opp]);
    }

    apply_move(boards[next_seat], chosen);
    if (chosen.discard >= 0 && disc_len[next_seat] < 12) {
      discards[next_seat][disc_len[next_seat]++] = chosen.discard;
    }
    if (boards[next_seat].total_cards() == 13) {
      evals[next_seat] = evaluate_board(boards[next_seat], obs.progressive);
      has_eval[next_seat] = true;
    }
    last_actor = next_seat;
  }

  for (int s = 0; s < n; ++s) {
    if (!has_eval[s]) evals[s] = evaluate_board(boards[s], obs.progressive);
  }
  return score_multi_outcome_cpp(evals, in_fl, n, my_idx, obs.progressive);
}

inline SimOutcome evaluate_1ply_leaf_cpp(
    const BotObsCpp& obs, const Move& cand_move, const Card* sampled_deck,
    const LiveDeck& base_live, const BoardEval* opp_fl_evals,
    const AlphaOFCModel* model, bool opp_use_nn, int leaf_cap = 27) {
  if (obs.street >= 4 || model == nullptr) {
    return simulate_rollout_outcome_cpp(obs, cand_move, sampled_deck, base_live, opp_fl_evals);
  }

  const int n = obs.num_players;
  const int my_idx = obs.player_index;
  Board boards[3]{};
  int streets[3]{};
  bool in_fl[3]{};
  int fl_cards[3]{};
  Card discards[3][12]{};
  int disc_len[3]{};

  boards[my_idx] = obs.my_board;
  apply_move(boards[my_idx], cand_move);
  streets[my_idx] = obs.street;
  disc_len[my_idx] = obs.my_discards_len;
  if (obs.my_discards_len > 0) {
    std::memcpy(discards[my_idx], obs.my_discards.data(), obs.my_discards_len);
  }
  if (cand_move.discard >= 0 && disc_len[my_idx] < 12) {
    discards[my_idx][disc_len[my_idx]++] = cand_move.discard;
  }

  for (int o = 0; o < obs.num_opponents; ++o) {
    const auto& opp = obs.opponents[o];
    int seat = opp.player_index;
    in_fl[seat] = opp.in_fl;
    fl_cards[seat] = opp.fl_card_count;
    if (opp.in_fl) {
      streets[seat] = 5;
    } else {
      boards[seat] = opp.board;
      streets[seat] = opp.street;
    }
  }

  auto make_step_obs = [&](int actor, int st, const Card* dealt, int deal_n) -> BotObsCpp {
    BotObsCpp step_obs;
    step_obs.num_players = n;
    step_obs.progressive = obs.progressive;
    step_obs.player_index = actor;
    step_obs.my_board = boards[actor];
    step_obs.my_discards_len = disc_len[actor];
    if (disc_len[actor] > 0) {
      std::memcpy(step_obs.my_discards.data(), discards[actor], disc_len[actor]);
    }
    step_obs.my_in_fl = false;
    step_obs.num_opponents = n - 1;
    step_obs.street = st;
    step_obs.dealt_len = deal_n;
    std::memcpy(step_obs.dealt.data(), dealt, deal_n);
    step_obs.button = obs.button;
    step_obs.is_last_to_act = true;
    for (int off = 1; off < n; ++off) {
      int opp_id = (actor + off) % n;
      auto& dst = step_obs.opponents[off - 1];
      dst.player_index = opp_id;
      dst.in_fl = in_fl[opp_id];
      dst.fl_card_count = fl_cards[opp_id];
      dst.street = streets[opp_id];
      if (!in_fl[opp_id]) {
        dst.board = boards[opp_id];
        if (dst.street < st) step_obs.is_last_to_act = false;
      }
    }
    return step_obs;
  };

  LiveDeck live = base_live;
  int dpos = 0;
  int last_actor = my_idx;

  while (true) {
    int next_seat = -1;
    for (int off = 1; off <= n; ++off) {
      int c = (last_actor + off) % n;
      if (!in_fl[c] && boards[c].total_cards() < 13) {
        next_seat = c;
        break;
      }
    }
    if (next_seat < 0) {
      return simulate_rollout_outcome_cpp(obs, cand_move, sampled_deck, base_live, opp_fl_evals);
    }

    int st = ++streets[next_seat];
    int deal_n = (st == 1) ? 5 : 3;
    const Card* dealt = sampled_deck + dpos;
    dpos += deal_n;
    for (int i = 0; i < deal_n; ++i) live.consume(dealt[i]);

    if (next_seat == my_idx) {
      BotObsCpp step_obs = make_step_obs(my_idx, st, dealt, deal_n);
      Move moves[27];
      int cnt = generate_street2plus_moves(boards[my_idx], dealt, moves);
      ObsFeatureCache leaf_cache = build_obs_feature_cache(step_obs);
      Board b = boards[my_idx];

      int eval_indices[27];
      int eval_cnt = 0;
      if (leaf_cap <= 0 || cnt <= leaf_cap) {
        for (int j = 0; j < cnt; ++j) eval_indices[eval_cnt++] = j;
      } else {
        double h_scores[27];
        int order[27];
        bool special[27]{};
        int s_left = std::max(0, 5 - st);
        int primary_opp = (my_idx + 1) % n;
        const Board* primary_vis = in_fl[primary_opp] ? nullptr : &boards[primary_opp];
        for (int j = 0; j < cnt; ++j) {
          apply_move(b, moves[j]);
          h_scores[j] = evaluate_partial_board_cpp(b, live, s_left, obs.progressive,
                                                   primary_vis, in_fl[primary_opp]);
          bool qq_top = false;
          if (b.top_len == 2 && boards[my_idx].top_len < 2) {
            int r0 = b.top[0] >> 2;
            int r1 = b.top[1] >> 2;
            if (r0 == r1 && r0 >= 10) qq_top = true;
          } else if (b.top_len == 3 && boards[my_idx].top_len < 3) {
            if (qualifies_fl_top(eval3(b.top[0], b.top[1], b.top[2]))) qq_top = true;
          }
          bool comp5 = false;
          if (b.mid_len == 5 && boards[my_idx].mid_len < 5) {
            if (score_category(eval5(b.mid[0], b.mid[1], b.mid[2], b.mid[3], b.mid[4])) >= CAT_ONE_PAIR) {
              comp5 = true;
            }
          }
          if (b.bot_len == 5 && boards[my_idx].bot_len < 5) {
            if (score_category(eval5(b.bot[0], b.bot[1], b.bot[2], b.bot[3], b.bot[4])) >= CAT_ONE_PAIR) {
              comp5 = true;
            }
          }
          special[j] = qq_top || comp5;
          order[j] = j;
          undo_move(b, moves[j]);
        }
        std::sort(order, order + cnt, [&](int a, int b_i) { return h_scores[a] > h_scores[b_i]; });

        const int base_keep = std::min(cnt, std::max(1, leaf_cap - 2));
        bool picked[27]{};
        for (int i = 0; i < base_keep; ++i) {
          int idx = order[i];
          eval_indices[eval_cnt++] = idx;
          picked[idx] = true;
        }
        int extra_special = 0;
        for (int i = base_keep; i < cnt && eval_cnt < leaf_cap && extra_special < 2; ++i) {
          int idx = order[i];
          if (special[idx] && !picked[idx]) {
            eval_indices[eval_cnt++] = idx;
            picked[idx] = true;
            extra_special++;
          }
        }
        for (int i = base_keep; i < cnt && eval_cnt < leaf_cap; ++i) {
          int idx = order[i];
          if (!picked[idx]) {
            eval_indices[eval_cnt++] = idx;
            picked[idx] = true;
          }
        }
      }

      thread_local float tl_leaf_feats[27 * FEATURE_DIM];
      NNOutput nn_outs[27];

      for (int e = 0; e < eval_cnt; ++e) {
        int idx = eval_indices[e];
        apply_move(b, moves[idx]);
        encode_afterstate_cached(leaf_cache, b, tl_leaf_feats + static_cast<size_t>(e) * FEATURE_DIM);
        undo_move(b, moves[idx]);
      }
      model->forward_batch(tl_leaf_feats, FEATURE_DIM, eval_cnt, nn_outs);

      double max_s = -1e9;
      double scores[27];
      bool hfs[27];
      for (int e = 0; e < eval_cnt; ++e) {
        bool hf = tl_leaf_feats[static_cast<size_t>(e) * FEATURE_DIM + 287] > 0.5f;
        hfs[e] = hf;
        scores[e] = static_cast<double>(nn_outs[e].policy_logit) - (hf ? 30.0 : 0.0);
        if (scores[e] > max_s) max_s = scores[e];
      }
      double w[27];
      double w_sum = 0.0;
      for (int e = 0; e < eval_cnt; ++e) {
        double ej = std::exp(std::max(-25.0, (scores[e] - max_s) / 0.35));
        w[e] = ej;
        w_sum += ej;
      }
      double ev_sum = 0.0, foul_sum = 0.0, fl_sum = 0.0;
      for (int e = 0; e < eval_cnt; ++e) {
        double pj = w[e] / w_sum;
        double evj = hfs[e] ? std::min(static_cast<double>(nn_outs[e].ev), -18.0)
                            : static_cast<double>(nn_outs[e].ev);
        double fvj = hfs[e] ? 1.0 : static_cast<double>(nn_outs[e].foul_prob);
        double flj = hfs[e] ? 0.0 : static_cast<double>(nn_outs[e].fl_prob);
        ev_sum += pj * evj;
        foul_sum += pj * fvj;
        fl_sum += pj * flj;
      }
      return SimOutcome{ev_sum, foul_sum, fl_sum, 0.0};
    }

    Move chosen{};
    if (opp_use_nn) {
      BotObsCpp step_obs = make_step_obs(next_seat, st, dealt, deal_n);
      chosen = nn_pick_move_batch_cpp(step_obs, *model, live, 8).move;
    } else {
      int primary_opp = (next_seat + 1) % n;
      const Board* opp_vis = in_fl[primary_opp] ? nullptr : &boards[primary_opp];
      chosen = fast_select_move_cpp(boards[next_seat], dealt, st, live, obs.progressive,
                                    opp_vis, in_fl[primary_opp]);
    }
    apply_move(boards[next_seat], chosen);
    if (chosen.discard >= 0 && disc_len[next_seat] < 12) {
      discards[next_seat][disc_len[next_seat]++] = chosen.discard;
    }
    last_actor = next_seat;
  }
}

inline SearchDecision run_puct_cpp(const BotObsCpp& obs, BotMode mode, int sims,
                                   const AlphaOFCModel* model, Rng& rng,
                                   double dirichlet_eps = 0.0,
                                   double temperature = 0.0,
                                   bool record_features = false,
                                   SearchMode search_mode = SearchMode::NeuralSH,
                                   bool opp_use_nn = true,
                                   double root_blend = 0.0) {
  SearchDecision res;
  uint64_t seen_mask = collect_seen_mask(obs);
  LiveDeck base_live;
  base_live.rebuild_from_seen(seen_mask);

  // Check exact Street 5 IP against completed non-FL opponents.
  bool all_opps_done = true;
  for (int o = 0; o < obs.num_opponents; ++o) {
    if (obs.opponents[o].in_fl || obs.opponents[o].board.total_cards() < 13) {
      all_opps_done = false;
      break;
    }
  }

  Move all_moves[232];
  int num_moves = (obs.street == 1)
                      ? generate_street1_moves(obs.dealt.data(), all_moves)
                      : generate_street2plus_moves(obs.my_board, obs.dealt.data(), all_moves);

  if (obs.street == 5 && all_opps_done) {
    BoardEval evals[3]{};
    bool in_fl[3]{};
    for (int o = 0; o < obs.num_opponents; ++o) {
      int seat = obs.opponents[o].player_index;
      evals[seat] = evaluate_board(obs.opponents[o].board, obs.progressive);
    }
    Board b = obs.my_board;
    int best_i = 0;
    double best_p = -1e9;
    res.cands.resize(num_moves);
    for (int i = 0; i < num_moves; ++i) {
      apply_move(b, all_moves[i]);
      if (record_features) encode_afterstate(obs, b, res.cands[i].features);
      BoardEval ev = evaluate_board(b, obs.progressive);
      undo_move(b, all_moves[i]);
      evals[obs.player_index] = ev;
      SimOutcome so = score_multi_outcome_cpp(evals, in_fl, obs.num_players,
                                              obs.player_index, obs.progressive);
      res.cands[i].move = all_moves[i];
      res.cands[i].visits = 1;
      res.cands[i].sum_ev = so.payoff;
      res.cands[i].sum_foul = so.foul_prob;
      res.cands[i].sum_fl = so.fl_prob;
      res.cands[i].prior = 1.0 / num_moves;
      if (so.payoff > best_p) { best_p = so.payoff; best_i = i; }
    }
    res.cands[best_i].completed_pi = 1.0;
    res.chosen = res.cands[best_i].move;
    res.chosen_idx = best_i;
    res.total_sims = num_moves;
    return res;
  }

  if (mode == BotMode::Heuristic) {
    Board b = obs.my_board;
    const Board* primary_vis = obs.opponents[0].in_fl ? nullptr : &obs.opponents[0].board;
    Move best_m = fast_select_move_cpp(b, obs.dealt.data(), obs.street, base_live,
                                       obs.progressive, primary_vis, obs.opponents[0].in_fl);
    res.chosen = best_m;
    res.total_sims = 1;
    return res;
  }

  // Score all legal moves (batched NEON NN when available) and keep up to 32 candidates on S1.
  const int pool_cap = (obs.street == 1) ? 28 : num_moves;
  struct RootMeta {
    int orig_idx = 0;
    Move move{};
    double prior_score = 0.0;
    double nn_ev = 0.0;
  };
  std::vector<RootMeta> scored(num_moves);
  std::vector<float> root_feats;
  std::vector<NNOutput> root_nn;
  Board b = obs.my_board;
  int s_left = std::max(0, 5 - obs.street);
  const Board* primary_vis = obs.opponents[0].in_fl ? nullptr : &obs.opponents[0].board;
  bool use_nn = (mode == BotMode::AlphaOFC && model != nullptr);
  ObsFeatureCache root_cache{};
  if (use_nn || record_features) {
    root_cache = build_obs_feature_cache(obs);
    root_feats.resize(static_cast<size_t>(num_moves) * FEATURE_DIM);
  }

  for (int i = 0; i < num_moves; ++i) {
    scored[i].orig_idx = i;
    scored[i].move = all_moves[i];
    apply_move(b, all_moves[i]);
    if (use_nn || record_features) {
      encode_afterstate_cached(root_cache, b, root_feats.data() + static_cast<size_t>(i) * FEATURE_DIM);
    }
    if (!use_nn) {
      double hv = evaluate_partial_board_cpp(b, base_live, s_left, obs.progressive,
                                             primary_vis, obs.opponents[0].in_fl);
      scored[i].nn_ev = hv;
      scored[i].prior_score = hv;
    }
    undo_move(b, all_moves[i]);
  }

  if (use_nn) {
    root_nn.resize(num_moves);
    model->forward_batch(root_feats.data(), FEATURE_DIM, num_moves, root_nn.data());
    for (int i = 0; i < num_moves; ++i) {
      const float* fp = root_feats.data() + static_cast<size_t>(i) * FEATURE_DIM;
      bool hard_foul = fp[287] > 0.5f;
      double nn_ev = hard_foul ? std::min(static_cast<double>(root_nn[i].ev), -18.0)
                               : static_cast<double>(root_nn[i].ev);
      scored[i].nn_ev = nn_ev;
      scored[i].prior_score = nn_prior_score_cpp(root_nn[i], hard_foul);
    }
  }

  std::sort(scored.begin(), scored.end(), [](const RootMeta& a, const RootMeta& b_c) {
    return a.prior_score > b_c.prior_score;
  });

  int keep = std::min(pool_cap, num_moves);
  auto push_cand = [&](const RootMeta& rm) {
    SearchCand sc;
    sc.move = rm.move;
    sc.prior_score = rm.prior_score;
    sc.nn_ev = rm.nn_ev;
    if (record_features) {
      std::memcpy(sc.features,
                  root_feats.data() + static_cast<size_t>(rm.orig_idx) * FEATURE_DIM,
                  sizeof(float) * FEATURE_DIM);
    }
    res.cands.push_back(std::move(sc));
  };

  res.cands.reserve(32);
  for (int i = 0; i < keep; ++i) push_cand(scored[i]);

  if (obs.street == 1 && num_moves > keep) {
    // Inject structural diversity up to strictly <= 32 candidates total.
    bool has_t[4]{};
    bool has_bs = false;
    auto check_b = [&](const Move& mv) {
      int tl = obs.my_board.top_len;
      int bl = obs.my_board.bot_len;
      int sc[4]{};
      for (int i = 0; i < mv.place_count; ++i) {
        if (mv.rows[i] == 0) tl++;
        else if (mv.rows[i] == 2) { bl++; sc[mv.cards[i] & 3]++; }
      }
      has_t[std::min(3, tl)] = true;
      if (bl >= 2 && (sc[0] >= 2 || sc[1] >= 2 || sc[2] >= 2 || sc[3] >= 2)) has_bs = true;
    };
    for (int i = 0; i < keep; ++i) check_b(res.cands[i].move);
    for (int i = keep; i < num_moves && static_cast<int>(res.cands.size()) < 32; ++i) {
      int tl = obs.my_board.top_len;
      int sc[4]{};
      int bl = obs.my_board.bot_len;
      for (int j = 0; j < scored[i].move.place_count; ++j) {
        if (scored[i].move.rows[j] == 0) tl++;
        else if (scored[i].move.rows[j] == 2) { bl++; sc[scored[i].move.cards[j] & 3]++; }
      }
      bool bs = bl >= 2 && (sc[0] >= 2 || sc[1] >= 2 || sc[2] >= 2 || sc[3] >= 2);
      if (!has_t[std::min(3, tl)] || (!has_bs && bs)) {
        has_t[std::min(3, tl)] = true;
        if (bs) has_bs = true;
        push_cand(scored[i]);
      }
    }
    keep = static_cast<int>(res.cands.size());
  }

  // Softmax priors
  double max_l = -1e9;
  for (int i = 0; i < keep; ++i) max_l = std::max(max_l, res.cands[i].prior_score);
  double L[36]{};
  double temp_p = use_nn ? 1.15 : 2.2;
  double sum_e = 0.0;
  for (int i = 0; i < keep; ++i) {
    L[i] = res.cands[i].prior_score - max_l;
    double e = std::exp(std::max(-20.0, L[i] / temp_p));
    res.cands[i].prior = e;
    sum_e += e;
  }
  for (int i = 0; i < keep; ++i) {
    res.cands[i].prior /= sum_e;
    res.cands[i].completed_pi = res.cands[i].prior;
  }

  // Pure NN / 0-sim evaluation
  if (sims <= 0 || keep == 1) {
    res.chosen = res.cands[0].move;
    res.chosen_idx = 0;
    res.cands[0].visits = 1;
    res.cands[0].sum_ev = res.cands[0].nn_ev;
    res.total_sims = 1;
    return res;
  }

  // Extract unseen cards array
  Card unseen_arr[52];
  int unseen_n = 0;
  uint64_t um = base_live.unseen_mask;
  while (um) {
    int c = __builtin_ctzll(um);
    unseen_arr[unseen_n++] = static_cast<Card>(c);
    um &= um - 1;
  }

  // Pre-solve FL boards for any FL opponent
  bool any_opp_fl = false;
  for (int o = 0; o < obs.num_opponents; ++o) if (obs.opponents[o].in_fl) any_opp_fl = true;
  struct FLEntry {
    BoardEval opp_evals[2]{};
    Card rem_deck[52]{};
    int rem_len = 0;
    LiveDeck live{};
  };
  std::vector<FLEntry> fl_ensemble;
  if (any_opp_fl) {
    int fl_cnt = std::min(24, std::max(6, sims / 4));
    fl_ensemble.resize(fl_cnt);
    Card pool[52];
    std::memcpy(pool, unseen_arr, unseen_n);
    for (int i = 0; i < fl_cnt; ++i) {
      shuffle_in_place(pool, unseen_n, rng);
      int ptr = 0;
      uint64_t rem_seen = seen_mask;
      for (int o = 0; o < obs.num_opponents; ++o) {
        if (obs.opponents[o].in_fl) {
          int cnt = std::clamp(obs.opponents[o].fl_card_count, 13, 17);
          Board solved = solve_fantasyland(pool + ptr, cnt, false,
                                           obs.num_players - 1, obs.progressive);
          fl_ensemble[i].opp_evals[o] = evaluate_board(solved, obs.progressive);
          for (int k = 0; k < cnt; ++k) rem_seen |= (1ULL << pool[ptr + k]);
          ptr += cnt;
        }
      }
      fl_ensemble[i].rem_len = unseen_n - ptr;
      std::memcpy(fl_ensemble[i].rem_deck, pool + ptr, fl_ensemble[i].rem_len);
      fl_ensemble[i].live.rebuild_from_seen(rem_seen);
    }
  }

  // Pre-generate CRN determinization pool so candidate i's v-th visit uses crn_deck[v],
  // cancelling Monte Carlo deck-luck variance across top contenders!
  const int total_target = sims;
  const int eff_target = (search_mode == SearchMode::Leaf1Ply && obs.street >= 4)
                             ? std::max(total_target, 160)
                             : total_target;
  const int crn_pool_n = std::max(eff_target + 16, keep);
  std::vector<std::array<Card, 52>> crn_decks(crn_pool_n);
  std::vector<int> crn_fl_idx(crn_pool_n);
  for (int v = 0; v < crn_pool_n; ++v) {
    if (any_opp_fl && !fl_ensemble.empty()) {
      int f_idx = v % static_cast<int>(fl_ensemble.size());
      crn_fl_idx[v] = f_idx;
      const auto& fe = fl_ensemble[f_idx];
      std::memcpy(crn_decks[v].data(), fe.rem_deck, fe.rem_len);
      shuffle_in_place(crn_decks[v], fe.rem_len, rng);
    } else {
      std::memcpy(crn_decks[v].data(), unseen_arr, unseen_n);
      shuffle_in_place(crn_decks[v], unseen_n, rng);
    }
  }

  BoardEval empty_fl[2]{};
  auto run_one_sim = [&](int cand_i, int v_idx) -> SimOutcome {
    const Card* s_deck = crn_decks[v_idx].data();
    const LiveDeck* s_live = &base_live;
    const BoardEval* opp_fl = empty_fl;
    if (any_opp_fl && !fl_ensemble.empty()) {
      const auto& fe = fl_ensemble[crn_fl_idx[v_idx]];
      s_live = &fe.live;
      opp_fl = fe.opp_evals;
    }
    if (use_nn && search_mode == SearchMode::Leaf1Ply) {
      return evaluate_1ply_leaf_cpp(obs, res.cands[cand_i].move, s_deck, *s_live,
                                    opp_fl, model, opp_use_nn);
    }
    if (use_nn && search_mode == SearchMode::NeuralSH) {
      return simulate_neural_rollout_cpp(obs, res.cands[cand_i].move, s_deck, *s_live,
                                         opp_fl, model, opp_use_nn);
    }
    if (use_nn && (search_mode == SearchMode::Hybrid || search_mode == SearchMode::Expectimax)) {
      SimOutcome so;
      so.payoff = simulate_neural_search_cpp(obs, res.cands[cand_i].move, s_deck, *s_live,
                                             opp_fl, model, search_mode);
      return so;
    }
    return simulate_rollout_outcome_cpp(obs, res.cands[cand_i].move, s_deck, *s_live, opp_fl);
  };

  if (search_mode == SearchMode::Leaf1Ply) {
    const bool gumbel_explore = (dirichlet_eps > 0.0);
    const double g_scale = (obs.street == 1 ? 0.65 : (obs.street == 2 ? 0.50 : 0.30));
    const int num_opps = std::max(1, obs.num_players - 1);
    const double sigma_scale = 1.4 / num_opps;

    double g[36]{};
    if (gumbel_explore) {
      for (int i = 0; i < keep; ++i) {
        double u = std::clamp(rng.next_f64(), 1e-12, 1.0 - 1e-12);
        g[i] = -std::log(-std::log(u));
      }
    }

    int K1 = std::min(keep, 8);
    int K2 = std::min(K1, 4);

    std::vector<int> active(keep);
    std::iota(active.begin(), active.end(), 0);
    std::sort(active.begin(), active.end(), [&](int a, int b_i) {
      double sa = gumbel_explore ? (g_scale * g[a] + L[a]) : L[a];
      double sb = gumbel_explore ? (g_scale * g[b_i] + L[b_i]) : L[b_i];
      return sa > sb;
    });
    active.resize(K1);

    int done_sims = 0;
    if (keep <= 4) {
      int per_arm = std::max(1, eff_target / K1);
      for (int r = 0; r < per_arm; ++r) {
        for (int idx : active) {
          int v_idx = std::min(res.cands[idx].visits, crn_pool_n - 1);
          SimOutcome so = run_one_sim(idx, v_idx);
          double val = (root_blend > 0.0 && use_nn && obs.street <= 2)
                           ? (1.0 - root_blend) * so.payoff + root_blend * res.cands[idx].nn_ev
                           : so.payoff;
          res.cands[idx].visits++;
          res.cands[idx].sum_ev += val;
          res.cands[idx].sum_foul += so.foul_prob;
          res.cands[idx].sum_fl += so.fl_prob;
          done_sims++;
        }
      }
    } else {
      int d1 = std::max(eff_target >= 24 ? 6 : 2, (eff_target / 2) / K1);
      for (int r = 0; r < d1; ++r) {
        for (int idx : active) {
          int v_idx = std::min(res.cands[idx].visits, crn_pool_n - 1);
          SimOutcome so = run_one_sim(idx, v_idx);
          double val = (root_blend > 0.0 && use_nn && obs.street <= 2)
                           ? (1.0 - root_blend) * so.payoff + root_blend * res.cands[idx].nn_ev
                           : so.payoff;
          res.cands[idx].visits++;
          res.cands[idx].sum_ev += val;
          res.cands[idx].sum_foul += so.foul_prob;
          res.cands[idx].sum_fl += so.fl_prob;
          done_sims++;
        }
      }

      double q_mean1 = 0.0;
      for (int idx : active) q_mean1 += res.cands[idx].sum_ev / res.cands[idx].visits;
      q_mean1 /= K1;
      const double prior_tie = 0.35 / std::sqrt(static_cast<double>(d1));
      std::sort(active.begin(), active.end(), [&](int a, int b_i) {
        double qa = res.cands[a].sum_ev / res.cands[a].visits;
        double qb = res.cands[b_i].sum_ev / res.cands[b_i].visits;
        double sa = gumbel_explore ? (g_scale * g[a] + L[a] + sigma_scale * (qa - q_mean1))
                                   : (qa + prior_tie * L[a]);
        double sb = gumbel_explore ? (g_scale * g[b_i] + L[b_i] + sigma_scale * (qb - q_mean1))
                                   : (qb + prior_tie * L[b_i]);
        return sa > sb;
      });
      active.resize(K2);

      int d2 = std::max(4, (eff_target - done_sims) / K2);
      for (int r = 0; r < d2; ++r) {
        for (int idx : active) {
          int v_idx = std::min(res.cands[idx].visits, crn_pool_n - 1);
          SimOutcome so = run_one_sim(idx, v_idx);
          double val = (root_blend > 0.0 && use_nn && obs.street <= 2)
                           ? (1.0 - root_blend) * so.payoff + root_blend * res.cands[idx].nn_ev
                           : so.payoff;
          res.cands[idx].visits++;
          res.cands[idx].sum_ev += val;
          res.cands[idx].sum_foul += so.foul_prob;
          res.cands[idx].sum_fl += so.fl_prob;
          done_sims++;
        }
      }
    }

    double q_mean_f = 0.0;
    for (int idx : active) q_mean_f += res.cands[idx].sum_ev / res.cands[idx].visits;
    q_mean_f /= static_cast<double>(active.size());

    int chosen_i = active[0];
    double best_final = -1e9;
    for (int idx : active) {
      double q = res.cands[idx].sum_ev / res.cands[idx].visits;
      double s = gumbel_explore ? (g_scale * g[idx] + L[idx] + sigma_scale * (q - q_mean_f)) : q;
      if (s > best_final) {
        best_final = s;
        chosen_i = idx;
      }
    }

    // Completed-Q improved policy target over all root candidates
    double w_sum = 0.0, wq_sum = 0.0;
    for (int i = 0; i < keep; ++i) {
      if (res.cands[i].visits > 0) {
        double q_i = res.cands[i].sum_ev / res.cands[i].visits;
        w_sum += res.cands[i].prior;
        wq_sum += res.cands[i].prior * q_i;
      }
    }
    double v_mix = (w_sum > 1e-9) ? (wq_sum / w_sum) : res.cands[0].nn_ev;
    double cp_scale = 0.85 / num_opps;
    double max_cp = -1e9;
    double cp_raw[36]{};
    for (int i = 0; i < keep; ++i) {
      double cq_i = (res.cands[i].visits > 0)
                        ? (res.cands[i].sum_ev / res.cands[i].visits)
                        : std::min(res.cands[i].nn_ev, v_mix);
      cp_raw[i] = L[i] + cp_scale * (cq_i - v_mix);
      max_cp = std::max(max_cp, cp_raw[i]);
    }
    double cp_sum = 0.0;
    for (int i = 0; i < keep; ++i) {
      res.cands[i].completed_pi = std::exp(std::max(-25.0, cp_raw[i] - max_cp));
      cp_sum += res.cands[i].completed_pi;
    }
    for (int i = 0; i < keep; ++i) res.cands[i].completed_pi /= cp_sum;

    res.chosen = res.cands[chosen_i].move;
    res.chosen_idx = chosen_i;
    res.total_sims = done_sims;
    return res;
  }

  if (search_mode == SearchMode::NeuralSH || search_mode == SearchMode::RolloutSH) {
    const bool gumbel_explore = (dirichlet_eps > 0.0);
    const double g_scale = (obs.street == 1 ? 0.80 : (obs.street == 2 ? 0.60 : 0.35));
    const int num_opps = std::max(1, obs.num_players - 1);
    const double sigma_scale = 1.6 / num_opps;

    double g[36]{};
    if (gumbel_explore) {
      for (int i = 0; i < keep; ++i) {
        double u = std::clamp(rng.next_f64(), 1e-12, 1.0 - 1e-12);
        g[i] = -std::log(-std::log(u));
      }
    }

    int M = std::min(keep, obs.street <= 2 ? 16 : (obs.street <= 4 ? 12 : 8));
    while (M > 2 && total_target < M * 2) M = std::max(2, (M + 1) / 2);

    std::vector<int> active(keep);
    std::iota(active.begin(), active.end(), 0);
    std::sort(active.begin(), active.end(), [&](int a, int b_i) {
      double sa = gumbel_explore ? (g_scale * g[a] + L[a]) : L[a];
      double sb = gumbel_explore ? (g_scale * g[b_i] + L[b_i]) : L[b_i];
      return sa > sb;
    });
    active.resize(M);

    int tmp_m = M, phases = 0;
    while (tmp_m > 1) {
      phases++;
      tmp_m = (tmp_m == 2) ? 1 : (tmp_m + 1) / 2;
    }

    int done_sims = 0;
    for (int p = 0; p < phases && active.size() > 1; ++p) {
      int m = static_cast<int>(active.size());
      int rem_phases = phases - p;
      int rem_budget = total_target - done_sims;
      if (rem_budget <= 0) break;
      int phase_budget = (p == phases - 1) ? rem_budget : (rem_budget / rem_phases);
      int per_arm = std::max(1, phase_budget / m);

      for (int r = 0; r < per_arm; ++r) {
        for (int idx : active) {
          int v_idx = std::min(res.cands[idx].visits, crn_pool_n - 1);
          SimOutcome so = run_one_sim(idx, v_idx);
          double val = (root_blend > 0.0 && use_nn && obs.street <= 2)
                           ? (1.0 - root_blend) * so.payoff + root_blend * res.cands[idx].nn_ev
                           : so.payoff;
          res.cands[idx].visits++;
          res.cands[idx].sum_ev += val;
          res.cands[idx].sum_foul += so.foul_prob;
          res.cands[idx].sum_fl += so.fl_prob;
          done_sims++;
        }
      }

      double q_mean = 0.0;
      for (int idx : active) {
        q_mean += res.cands[idx].visits > 0
                      ? (res.cands[idx].sum_ev / res.cands[idx].visits)
                      : res.cands[idx].nn_ev;
      }
      q_mean /= m;

      bool is_final = (p == phases - 1 || m == 2);
      std::sort(active.begin(), active.end(), [&](int a, int b_i) {
        double qa = res.cands[a].visits > 0 ? (res.cands[a].sum_ev / res.cands[a].visits)
                                            : res.cands[a].nn_ev;
        double qb = res.cands[b_i].visits > 0 ? (res.cands[b_i].sum_ev / res.cands[b_i].visits)
                                              : res.cands[b_i].nn_ev;
        double sa = 0.0, sb = 0.0;
        if (gumbel_explore) {
          sa = g_scale * g[a] + L[a] + sigma_scale * (qa - q_mean);
          sb = g_scale * g[b_i] + L[b_i] + sigma_scale * (qb - q_mean);
        } else if (is_final) {
          sa = qa;
          sb = qb;
        } else {
          sa = qa + (0.20 / std::sqrt(1.0 + res.cands[a].visits)) * L[a];
          sb = qb + (0.20 / std::sqrt(1.0 + res.cands[b_i].visits)) * L[b_i];
        }
        return sa > sb;
      });
      int keep_m = (m == 2) ? 1 : (m + 1) / 2;
      active.resize(keep_m);
    }

    int chosen_i = active.empty() ? 0 : active[0];

    // Completed-Q improved policy target over all root candidates
    double w_sum = 0.0, wq_sum = 0.0;
    for (int i = 0; i < keep; ++i) {
      if (res.cands[i].visits > 0) {
        double q_i = res.cands[i].sum_ev / res.cands[i].visits;
        w_sum += res.cands[i].prior;
        wq_sum += res.cands[i].prior * q_i;
      }
    }
    double v_mix = (w_sum > 1e-9) ? (wq_sum / w_sum) : res.cands[0].nn_ev;
    double cp_scale = 0.85 / num_opps;
    double max_cp = -1e9;
    double cp_raw[36]{};
    for (int i = 0; i < keep; ++i) {
      double cq_i = (res.cands[i].visits > 0)
                        ? (res.cands[i].sum_ev / res.cands[i].visits)
                        : std::min(res.cands[i].nn_ev, v_mix);
      cp_raw[i] = L[i] + cp_scale * (cq_i - v_mix);
      max_cp = std::max(max_cp, cp_raw[i]);
    }
    double cp_sum = 0.0;
    for (int i = 0; i < keep; ++i) {
      res.cands[i].completed_pi = std::exp(std::max(-25.0, cp_raw[i] - max_cp));
      cp_sum += res.cands[i].completed_pi;
    }
    for (int i = 0; i < keep; ++i) res.cands[i].completed_pi /= cp_sum;

    res.chosen = res.cands[chosen_i].move;
    res.chosen_idx = chosen_i;
    res.total_sims = done_sims;
    return res;
  }

  // Legacy PUCT path (for baseline comparisons & Rollout / Hybrid / Expectimax)
  if (dirichlet_eps > 0.0 && keep > 1) {
    double dir[36]{};
    sample_dirichlet(keep, 0.3, dir, rng);
    for (int i = 0; i < keep; ++i) {
      res.cands[i].prior = (1.0 - dirichlet_eps) * res.cands[i].prior + dirichlet_eps * dir[i];
    }
  }

  const double c_puct = 2.2;
  const double ev_scale = 10.0 * (obs.num_players - 1);
  auto blend_rollout_value = [&](double rollout_p, double nn_ev) -> double {
    if (!use_nn || search_mode != SearchMode::Rollout) return rollout_p;
    if (obs.street == 1) return 0.62 * rollout_p + 0.38 * nn_ev;
    if (obs.street == 2) return 0.68 * rollout_p + 0.32 * nn_ev;
    if (obs.street == 3) return 0.82 * rollout_p + 0.18 * nn_ev;
    return rollout_p;
  };

  int init_cands = std::min(keep, 14);
  int done_sims = 0;
  for (int i = 0; i < init_cands && done_sims < total_target; ++i) {
    int v_idx = res.cands[i].visits;
    SimOutcome so = run_one_sim(i, v_idx);
    double val = blend_rollout_value(so.payoff, res.cands[i].nn_ev);
    res.cands[i].visits++;
    res.cands[i].sum_ev += val;
    res.cands[i].sum_foul += so.foul_prob;
    res.cands[i].sum_fl += so.fl_prob;
    done_sims++;
  }

  while (done_sims < total_target) {
    double sqrt_n = std::sqrt(static_cast<double>(done_sims + 1));
    double sum_q = 0.0;
    int sum_v = 0;
    for (int i = 0; i < keep; ++i) {
      if (res.cands[i].visits > 0) {
        sum_q += res.cands[i].sum_ev;
        sum_v += res.cands[i].visits;
      }
    }
    double fpu = sum_v > 0 ? (sum_q / sum_v - 1.5) : 0.0;

    int best_i = 0;
    double best_ucb = -1e9;
    for (int i = 0; i < keep; ++i) {
      double q = res.cands[i].visits > 0 ? (res.cands[i].sum_ev / res.cands[i].visits) : fpu;
      double u = c_puct * ev_scale * res.cands[i].prior * (sqrt_n / (1.0 + res.cands[i].visits));
      if (q + u > best_ucb) { best_ucb = q + u; best_i = i; }
    }

    int v_idx = std::min(res.cands[best_i].visits, crn_pool_n - 1);
    SimOutcome so = run_one_sim(best_i, v_idx);
    double val = blend_rollout_value(so.payoff, res.cands[best_i].nn_ev);
    res.cands[best_i].visits++;
    res.cands[best_i].sum_ev += val;
    res.cands[best_i].sum_foul += so.foul_prob;
    res.cands[best_i].sum_fl += so.fl_prob;
    done_sims++;
  }

  // Pick action
  int chosen_i = 0;
  if (temperature > 0.05 && done_sims > 0) {
    double probs[36]{};
    double p_sum = 0.0;
    double inv_t = 1.0 / temperature;
    for (int i = 0; i < keep; ++i) {
      probs[i] = res.cands[i].visits > 0 ? std::pow(static_cast<double>(res.cands[i].visits), inv_t) : 0.0;
      p_sum += probs[i];
    }
    if (p_sum > 0.0) {
      double r = rng.next_f64() * p_sum;
      double acc = 0.0;
      for (int i = 0; i < keep; ++i) {
        acc += probs[i];
        if (r <= acc) { chosen_i = i; break; }
      }
    }
  } else {
    int max_v = 0;
    for (int i = 0; i < keep; ++i) max_v = std::max(max_v, res.cands[i].visits);
    int min_req = std::max(1, static_cast<int>(max_v * 0.6));
    double best_ev = -1e9;
    for (int i = 0; i < keep; ++i) {
      if (res.cands[i].visits < min_req) continue;
      double ev = res.cands[i].sum_ev / res.cands[i].visits;
      if (ev > best_ev) {
        best_ev = ev;
        chosen_i = i;
      }
    }
  }

  const int num_opps = std::max(1, obs.num_players - 1);
  double sum_vis = 0.0;
  double max_q = -1e9;
  for (int i = 0; i < keep; ++i) {
    sum_vis += std::max(0, res.cands[i].visits);
    if (res.cands[i].visits > 0) {
      max_q = std::max(max_q, res.cands[i].sum_ev / res.cands[i].visits);
    }
  }
  double q_temp = 2.5 * num_opps;
  double q_sum = 0.0;
  double q_prob[36]{};
  for (int i = 0; i < keep; ++i) {
    if (res.cands[i].visits >= 2) {
      double q_i = res.cands[i].sum_ev / res.cands[i].visits;
      q_prob[i] = std::exp(std::max(-25.0, (q_i - max_q) / q_temp));
      q_sum += q_prob[i];
    }
  }
  for (int i = 0; i < keep; ++i) {
    double vp = (sum_vis > 0.0) ? (res.cands[i].visits / sum_vis) : res.cands[i].prior;
    double qp = (q_sum > 1e-9) ? (q_prob[i] / q_sum) : vp;
    res.cands[i].completed_pi = 0.85 * vp + 0.15 * qp;
  }

  res.chosen = res.cands[chosen_i].move;
  res.chosen_idx = chosen_i;
  res.total_sims = done_sims;
  return res;
}

} // namespace aofc
