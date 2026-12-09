#include "features.hpp"
#include "nn_infer.hpp"
#include "ofc_engine.hpp"
#include "puct.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace aofc;

constexpr uint32_t SHARD_MAGIC = 0x33464F41u; // "AOF3" (v3 with 352-dim features & cand foul/fl)

struct RawDecisionSample {
  uint16_t num_cands = 0;
  uint16_t played_idx = 0;
  uint8_t hand_idx = 0;
  uint8_t seat = 0;
  float z_ev = 0.0f;
  float y_foul = 0.0f;
  float y_fl = 0.0f;
  std::vector<float> pi;
  std::vector<float> cand_q;
  std::vector<float> cand_visits;
  std::vector<float> cand_foul;
  std::vector<float> cand_fl;
  std::vector<uint64_t> masks; // num_cands * 4 (top, mid, bot, dead)
  std::vector<float> dense;    // num_cands * DENSE_DIM (indices 208..FEATURE_DIM-1)
};

inline void pack_feature_vec(const float* fvec, uint64_t* out_masks4, float* out_dense) {
  uint64_t m_top = 0, m_mid = 0, m_bot = 0, m_dead = 0;
  for (int c = 0; c < 52; ++c) {
    if (fvec[c] > 0.5f) m_top |= (1ULL << c);
    if (fvec[52 + c] > 0.5f) m_mid |= (1ULL << c);
    if (fvec[104 + c] > 0.5f) m_bot |= (1ULL << c);
    if (fvec[156 + c] > 0.5f) m_dead |= (1ULL << c);
  }
  out_masks4[0] = m_top;
  out_masks4[1] = m_mid;
  out_masks4[2] = m_bot;
  out_masks4[3] = m_dead;
  std::memcpy(out_dense, fvec + 208, sizeof(float) * DENSE_DIM);
}

struct SeatSpec {
  BotMode mode = BotMode::Heuristic;
  SearchMode search = SearchMode::NeuralSH;
  int sims = 0;
  const AlphaOFCModel* model = nullptr;
  bool opp_nn = true;
  double root_blend = 0.0;
};

struct SequenceResult {
  double total_scores[3]{};
  double disc92_scores[3]{};
  double base_scores[3]{};
  bool base_fouls[3]{};
  bool base_fl[3]{};
  bool base_stays_fl[3]{};
  int base_roys[3]{};
  double move_ms_sum[3]{};
  int move_cnt[3]{};
  std::vector<RawDecisionSample> samples;
};

inline SequenceResult play_sequence(int num_players, const Card decks[4][52], int button_start,
                                    const SeatSpec specs[3], Rng& rng,
                                    bool collect_samples, double dirichlet_eps,
                                    int init_fl_p0 = 0) {
  SequenceResult out;
  int next_fl[3]{};
  if (init_fl_p0 > 0) next_fl[0] = init_fl_p0;
  int button = button_start;
  bool last_had_fl = false;
  double disc_gamma = 1.0;

  constexpr int MAX_CHAIN = 4;
  std::vector<std::array<double, 3>> hand_scores;
  std::vector<std::array<BoardEval, 3>> hand_evals;
  std::vector<std::array<bool, 3>> hand_was_fl;

  for (int h = 0; h < MAX_CHAIN; ++h) {
    if (h > 0 && !last_had_fl) button = (button + 1) % num_players;
    const Card* deck = decks[h];
    int dpos = 0;

    Board boards[3]{};
    Card discards[3][12]{};
    int disc_len[3]{};
    bool in_fl[3]{};
    int fl_cards[3]{};
    int streets[3]{};
    BoardEval evals[3]{};

    for (int s = 0; s < num_players; ++s) {
      if (next_fl[s] > 0) {
        in_fl[s] = true;
        fl_cards[s] = next_fl[s];
      }
    }

    // Solve FL seats first (exact B&B)
    for (int s = 0; s < num_players; ++s) {
      if (in_fl[s]) {
        const Card* fl_hand = deck + dpos;
        dpos += fl_cards[s];
        bool opp_fl = false;
        for (int o = 0; o < num_players; ++o) if (o != s && in_fl[o]) opp_fl = true;
        boards[s] = solve_fantasyland(fl_hand, fl_cards[s], opp_fl, num_players - 1, true);
        streets[s] = 5;
        evals[s] = evaluate_board(boards[s], true);
      }
    }

    // Play normal streets 1..5 clockwise from (button + 1) % num_players
    int last_actor = button;
    while (true) {
      int actor = -1;
      for (int off = 1; off <= num_players; ++off) {
        int cand = (last_actor + off) % num_players;
        if (!in_fl[cand] && boards[cand].total_cards() < 13) {
          actor = cand;
          break;
        }
      }
      if (actor < 0) break;

      int st = ++streets[actor];
      int deal_n = (st == 1) ? 5 : 3;
      const Card* dealt = deck + dpos;
      dpos += deal_n;

      BotObsCpp obs;
      obs.num_players = num_players;
      obs.progressive = true;
      obs.player_index = actor;
      obs.my_board = boards[actor];
      obs.my_discards_len = disc_len[actor];
      std::memcpy(obs.my_discards.data(), discards[actor], disc_len[actor]);
      obs.my_in_fl = false;
      obs.num_opponents = num_players - 1;
      obs.street = st;
      obs.dealt_len = deal_n;
      std::memcpy(obs.dealt.data(), dealt, deal_n);
      obs.button = button;
      obs.is_last_to_act = true;
      for (int off = 1; off < num_players; ++off) {
        int opp_id = (actor + off) % num_players;
        auto& dst = obs.opponents[off - 1];
        dst.player_index = opp_id;
        dst.in_fl = in_fl[opp_id];
        dst.fl_card_count = fl_cards[opp_id];
        dst.street = streets[opp_id];
        if (!in_fl[opp_id]) {
          dst.board = boards[opp_id];
          if (dst.street < st) obs.is_last_to_act = false;
        }
      }

      auto t0 = std::chrono::steady_clock::now();
      double temp = collect_samples ? (st == 1 ? 0.80 : (st == 2 ? 0.45 : 0.0)) : 0.0;
      double d_eps = collect_samples ? (st <= 2 ? dirichlet_eps : (st <= 4 ? dirichlet_eps * 0.5 : 0.0)) : 0.0;
      SearchDecision dec = run_puct_cpp(obs, specs[actor].mode, specs[actor].sims,
                                        specs[actor].model, rng, d_eps, temp,
                                        collect_samples && st <= 4, specs[actor].search,
                                        specs[actor].opp_nn, specs[actor].root_blend);
      auto t1 = std::chrono::steady_clock::now();
      out.move_ms_sum[actor] += std::chrono::duration<double, std::milli>(t1 - t0).count();
      out.move_cnt[actor]++;

      if (collect_samples && st <= 4 && !dec.cands.empty()) {
        RawDecisionSample smp;
        int k = static_cast<int>(dec.cands.size());
        smp.num_cands = static_cast<uint16_t>(k);
        smp.played_idx = static_cast<uint16_t>(dec.chosen_idx);
        smp.hand_idx = static_cast<uint8_t>(h);
        smp.seat = static_cast<uint8_t>(actor);
        smp.pi.resize(k);
        smp.cand_q.resize(k);
        smp.cand_visits.resize(k);
        smp.cand_foul.resize(k);
        smp.cand_fl.resize(k);
        smp.masks.resize(k * 4);
        smp.dense.resize(k * DENSE_DIM);

        double sum_w = 0.0;
        for (int i = 0; i < k; ++i) {
          double v = static_cast<double>(dec.cands[i].visits);
          double cp = dec.cands[i].completed_pi;
          smp.pi[i] = static_cast<float>(cp > 0.0 ? cp : 0.0);
          smp.cand_visits[i] = static_cast<float>(v);
          smp.cand_q[i] = v > 0.0 ? static_cast<float>(dec.cands[i].sum_ev / v) : 0.0f;
          smp.cand_foul[i] = v > 0.0 ? static_cast<float>(dec.cands[i].sum_foul / v) : 0.0f;
          smp.cand_fl[i] = v > 0.0 ? static_cast<float>(dec.cands[i].sum_fl / v) : 0.0f;
          sum_w += smp.pi[i];
        }
        for (int i = 0; i < k; ++i) {
          smp.pi[i] = sum_w > 0.0 ? static_cast<float>(smp.pi[i] / sum_w)
                                  : static_cast<float>(dec.cands[i].prior);
          pack_feature_vec(dec.cands[i].features, &smp.masks[i * 4], &smp.dense[i * DENSE_DIM]);
        }
        out.samples.push_back(std::move(smp));
      }

      apply_move(boards[actor], dec.chosen);
      if (dec.chosen.discard >= 0) {
        discards[actor][disc_len[actor]++] = dec.chosen.discard;
      }
      last_actor = actor;
    }

    for (int s = 0; s < num_players; ++s) {
      if (!in_fl[s]) evals[s] = evaluate_board(boards[s], true);
    }

    std::array<double, 3> sc{};
    for (int i = 0; i < num_players; ++i) {
      for (int j = i + 1; j < num_players; ++j) {
        int pair_pts = score_showdown_pair(evals[i], evals[j]);
        sc[i] += pair_pts;
        sc[j] -= pair_pts;
      }
      out.total_scores[i] += sc[i];
      out.disc92_scores[i] += disc_gamma * sc[i];
    }
    disc_gamma *= 0.92;

    if (h == 0) {
      for (int s = 0; s < num_players; ++s) {
        out.base_scores[s] = sc[s];
        out.base_fouls[s] = evals[s].fouled;
        out.base_fl[s] = evals[s].qualifies_fl;
        out.base_stays_fl[s] = evals[s].stays_fl;
        out.base_roys[s] = evals[s].total_roy;
      }
    }

    std::array<BoardEval, 3> ev_arr{evals[0], evals[1], evals[2]};
    std::array<bool, 3> fl_arr{in_fl[0], in_fl[1], in_fl[2]};
    hand_scores.push_back(sc);
    hand_evals.push_back(ev_arr);
    hand_was_fl.push_back(fl_arr);

    last_had_fl = false;
    bool any_next_fl = false;
    for (int s = 0; s < num_players; ++s) {
      if (in_fl[s]) last_had_fl = true;
      next_fl[s] = in_fl[s] ? (evals[s].stays_fl ? 14 : 0) : evals[s].fl_entry_cards;
      if (next_fl[s] > 0) any_next_fl = true;
    }
    if (!any_next_fl) break;
  }

  // Compute true discounted multi-hand target z_ev + auxiliary targets y_foul, y_fl
  if (collect_samples) {
    for (auto& smp : out.samples) {
      int h0 = smp.hand_idx;
      int s = smp.seat;
      double disc_ev = 0.0;
      double gamma = 1.0;
      for (size_t j = h0; j < hand_scores.size(); ++j) {
        disc_ev += gamma * hand_scores[j][s];
        gamma *= 0.92;
      }
      const auto& ev = hand_evals[h0][s];
      bool was_fl = hand_was_fl[h0][s];
      bool hit_fl = was_fl ? ev.stays_fl : ev.qualifies_fl;
      smp.z_ev = static_cast<float>(disc_ev);
      smp.y_foul = ev.fouled ? 1.0f : 0.0f;
      smp.y_fl = hit_fl ? 1.0f : 0.0f;
    }
  }
  return out;
}

static SearchMode parse_search_mode(const std::string& search_arg) {
  if (search_arg == "rollout") return SearchMode::Rollout;
  if (search_arg == "hybrid") return SearchMode::Hybrid;
  if (search_arg == "rollout_sh") return SearchMode::RolloutSH;
  if (search_arg == "neural_sh") return SearchMode::NeuralSH;
  if (search_arg == "leaf1ply") return SearchMode::Leaf1Ply;
  return SearchMode::Expectimax;
}

static SeatSpec parse_spec(const std::string& weights_arg, const std::string& search_arg,
                           int sims, std::unique_ptr<AlphaOFCModel>& model_holder,
                           bool opp_nn = true, double root_blend = 0.0) {
  SeatSpec sp;
  sp.sims = sims;
  sp.opp_nn = opp_nn;
  sp.root_blend = root_blend;
  if (weights_arg == "heuristic") {
    sp.mode = BotMode::Heuristic;
    sp.search = SearchMode::Rollout;
  } else if (weights_arg == "mcts" || weights_arg == "v1-mcts") {
    sp.mode = BotMode::V1MCTS;
    sp.search = SearchMode::Rollout;
  } else {
    model_holder = std::make_unique<AlphaOFCModel>(AlphaOFCModel::load(weights_arg));
    sp.mode = BotMode::AlphaOFC;
    sp.search = parse_search_mode(search_arg);
    sp.model = model_holder.get();
  }
  return sp;
}

static int run_parity_check(const std::string& weights_path) {
  std::unique_ptr<AlphaOFCModel> model;
  if (!weights_path.empty()) {
    model = std::make_unique<AlphaOFCModel>(AlphaOFCModel::load(weights_path));
  }

  // Case 1: 2P Street 2 position matching TypeScript parity test
  BotObsCpp obs2;
  obs2.num_players = 2;
  obs2.progressive = true;
  obs2.player_index = 0;
  obs2.my_board.top[0] = 43; obs2.my_board.top_len = 1;           // Qs
  obs2.my_board.mid[0] = 36; obs2.my_board.mid[1] = 37; obs2.my_board.mid_len = 2; // Jc, Jd
  obs2.my_board.bot[0] = 51; obs2.my_board.bot[1] = 47; obs2.my_board.bot_len = 2; // As, Ks
  obs2.my_discards[0] = 2; obs2.my_discards_len = 1;              // 2h
  obs2.street = 2;
  obs2.dealt[0] = 42; obs2.dealt[1] = 23; obs2.dealt[2] = 7; obs2.dealt_len = 3; // Qh, 7s, 3s
  obs2.button = 1;
  obs2.is_last_to_act = false;
  obs2.num_opponents = 1;
  obs2.opponents[0].player_index = 1;
  obs2.opponents[0].street = 1;
  obs2.opponents[0].board.top[0] = 48; obs2.opponents[0].board.top_len = 1; // Ac
  obs2.opponents[0].board.mid[0] = 30; obs2.opponents[0].board.mid[1] = 29; obs2.opponents[0].board.mid_len = 2; // 9h, 9d
  obs2.opponents[0].board.bot[0] = 35; obs2.opponents[0].board.bot[1] = 31; obs2.opponents[0].board.bot_len = 2; // Ts, 9s

  Board cand = obs2.my_board;
  cand.push(0, 42); // Qh to Top
  cand.push(2, 23); // 7s to Bot

  float feat[FEATURE_DIM];
  encode_afterstate(obs2, cand, feat);

  std::cout << std::setprecision(7);
  std::cout << "{\"features\":[";
  for (int i = 0; i < FEATURE_DIM; ++i) {
    if (i > 0) std::cout << ",";
    std::cout << feat[i];
  }
  std::cout << "]";
  if (model) {
    NNOutput nn = model->forward(feat);
    // Verify batched NEON forward matches single forward across 7 varied inputs
    float batch_feats[7 * FEATURE_DIM];
    NNOutput batch_out[7];
    for (int b = 0; b < 7; ++b) {
      for (int j = 0; j < FEATURE_DIM; ++j) {
        batch_feats[b * FEATURE_DIM + j] = (b == 0) ? feat[j] : (((j * (b + 3)) % 11) * 0.08f);
      }
    }
    model->forward_batch(batch_feats, FEATURE_DIM, 7, batch_out);
    for (int b = 0; b < 7; ++b) {
      NNOutput single = model->forward(batch_feats + b * FEATURE_DIM);
      if (std::abs(single.ev - batch_out[b].ev) > 1e-4f ||
          std::abs(single.foul_prob - batch_out[b].foul_prob) > 1e-5f ||
          std::abs(single.fl_prob - batch_out[b].fl_prob) > 1e-5f ||
          std::abs(single.policy_logit - batch_out[b].policy_logit) > 1e-5f) {
        std::cerr << "forward_batch parity mismatch at idx " << b << "\n";
        return 2;
      }
    }
    std::cout << ",\"nn\":{\"ev\":" << nn.ev << ",\"foul\":" << nn.foul_prob
              << ",\"fl\":" << nn.fl_prob << ",\"logit\":" << nn.policy_logit << "}";
  }
  std::cout << "}\n";
  return 0;
}

int main(int argc, char** argv) {
  std::string mode = "arena";
  int players = 2;
  int games = 1000;
  int pairs = 100;
  int sims = 80;
  int simsA = 120;
  int simsB = 120;
  int threads = 12;
  uint64_t seed = 424242;
  std::string weights = "mcts";
  std::string weightsA = "mcts";
  std::string weightsB = "heuristic";
  std::string search = "rollout";
  std::string searchA = "rollout";
  std::string searchB = "rollout";
  bool opp_nn = true;
  bool opp_nnA = true;
  bool opp_nnB = true;
  double root_blend = 0.0;
  double root_blendA = 0.0;
  double root_blendB = 0.0;
  std::string out_path = "shard.bin";

  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto next = [&]() -> std::string {
      return (i + 1 < argc) ? std::string(argv[++i]) : "";
    };
    if (k == "--mode") mode = next();
    else if (k == "--players") players = std::stoi(next());
    else if (k == "--games") games = std::stoi(next());
    else if (k == "--pairs") pairs = std::stoi(next());
    else if (k == "--sims") sims = std::stoi(next());
    else if (k == "--simsA") simsA = std::stoi(next());
    else if (k == "--simsB") simsB = std::stoi(next());
    else if (k == "--threads") threads = std::stoi(next());
    else if (k == "--seed") seed = std::stoull(next());
    else if (k == "--weights") weights = next();
    else if (k == "--weightsA") weightsA = next();
    else if (k == "--weightsB") weightsB = next();
    else if (k == "--search") search = next();
    else if (k == "--searchA") searchA = next();
    else if (k == "--searchB") searchB = next();
    else if (k == "--opp-nn") opp_nn = (std::stoi(next()) != 0);
    else if (k == "--opp-nnA") opp_nnA = (std::stoi(next()) != 0);
    else if (k == "--opp-nnB") opp_nnB = (std::stoi(next()) != 0);
    else if (k == "--root-blend") root_blend = std::stod(next());
    else if (k == "--root-blendA") root_blendA = std::stod(next());
    else if (k == "--root-blendB") root_blendB = std::stod(next());
    else if (k == "--out") out_path = next();
  }

  tables(); // Init lookup tables before spawning threads

  if (mode == "parity-check") {
    return run_parity_check(weights == "mcts" ? "" : weights);
  }

  if (mode == "fl-calibrate") {
    std::unique_ptr<AlphaOFCModel> model;
    SeatSpec sp = parse_spec(weights, search, sims, model, opp_nn, root_blend);
    SeatSpec specs[3] = {sp, sp, sp};
    const int n_games = std::max(200, games);
    for (int fl_cnt : {0, 14, 15, 16, 17}) {
      std::atomic<int> next_g{0};
      std::mutex io_mtx;
      double sum_h0 = 0.0, sum_undisc = 0.0, sum_disc92 = 0.0, sum_sq = 0.0;
      int stay_cnt = 0;
      std::vector<std::thread> pool;
      for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&, t]() {
          Rng rng(seed ^ (static_cast<uint64_t>(t + 1) * 0x9e3779b97f4a7c15ULL) ^ (fl_cnt * 131));
          Card base[52];
          for (int c = 0; c < 52; ++c) base[c] = static_cast<Card>(c);
          double l_h0 = 0.0, l_und = 0.0, l_d92 = 0.0, l_sq = 0.0;
          int l_stay = 0;
          while (true) {
            int g = next_g.fetch_add(1);
            if (g >= n_games) break;
            Card decks[4][52];
            for (int h = 0; h < 4; ++h) {
              std::memcpy(decks[h], base, 52);
              shuffle_in_place(decks[h], 52, rng);
            }
            SequenceResult res = play_sequence(2, decks, g % 2, specs, rng, false, 0.0, fl_cnt);
            l_h0 += res.base_scores[0];
            l_und += res.total_scores[0];
            l_d92 += res.disc92_scores[0];
            l_sq += res.total_scores[0] * res.total_scores[0];
            if (fl_cnt > 0 && res.base_stays_fl[0]) l_stay++;
          }
          std::lock_guard<std::mutex> lk(io_mtx);
          sum_h0 += l_h0;
          sum_undisc += l_und;
          sum_disc92 += l_d92;
          sum_sq += l_sq;
          stay_cnt += l_stay;
        });
      }
      for (auto& th : pool) th.join();
      double mean_und = sum_undisc / n_games;
      double var = std::max(0.0, sum_sq / n_games - mean_und * mean_und);
      double se = std::sqrt(var / n_games);
      std::cout << std::fixed << std::setprecision(2)
                << "[fl-cal] fl_cards=" << fl_cnt
                << " hands=" << n_games
                << " h0=" << (sum_h0 / n_games)
                << " chain_undisc=" << mean_und << " +/- " << se
                << " chain_disc92=" << (sum_disc92 / n_games)
                << " stay%=" << (100.0 * stay_cnt / n_games) << "\n";
    }
    return 0;
  }

  if (mode == "selfplay") {
    std::unique_ptr<AlphaOFCModel> model;
    SeatSpec sp = parse_spec(weights, search, sims, model, opp_nn, root_blend);
    SeatSpec specs[3] = {sp, sp, sp};

    std::atomic<int> next_game{0};
    std::mutex io_mtx;
    std::vector<RawDecisionSample> all_samples;
    int total_fouls = 0, total_fl = 0, total_hands = 0;

    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) {
      pool.emplace_back([&, t]() {
        Rng rng(seed ^ (static_cast<uint64_t>(t + 1) * 0x9e3779b97f4a7c15ULL));
        Card base[52];
        for (int c = 0; c < 52; ++c) base[c] = static_cast<Card>(c);
        std::vector<RawDecisionSample> local_samples;
        int l_fouls = 0, l_fl = 0, l_hands = 0;

        while (true) {
          int g = next_game.fetch_add(1);
          if (g >= games) break;

          Card decks[4][52];
          for (int h = 0; h < 4; ++h) {
            std::memcpy(decks[h], base, 52);
            shuffle_in_place(decks[h], 52, rng);
          }
          int btn = g % players;
          SequenceResult seq = play_sequence(players, decks, btn, specs, rng, true, 0.25);
          for (int s = 0; s < players; ++s) {
            l_fouls += seq.base_fouls[s] ? 1 : 0;
            l_fl += seq.base_fl[s] ? 1 : 0;
            l_hands++;
          }
          for (auto& smp : seq.samples) {
            local_samples.push_back(std::move(smp));
          }
        }
        std::lock_guard<std::mutex> lk(io_mtx);
        total_fouls += l_fouls;
        total_fl += l_fl;
        total_hands += l_hands;
        for (auto& smp : local_samples) all_samples.push_back(std::move(smp));
      });
    }
    for (auto& th : pool) th.join();

    std::ofstream out(out_path, std::ios::binary);
    uint32_t magic = SHARD_MAGIC;
    uint32_t n_rec = static_cast<uint32_t>(all_samples.size());
    uint32_t feat_dim = static_cast<uint32_t>(FEATURE_DIM);
    out.write(reinterpret_cast<const char*>(&magic), 4);
    out.write(reinterpret_cast<const char*>(&n_rec), 4);
    out.write(reinterpret_cast<const char*>(&feat_dim), 4);
    for (const auto& s : all_samples) {
      out.write(reinterpret_cast<const char*>(&s.num_cands), 2);
      out.write(reinterpret_cast<const char*>(&s.played_idx), 2);
      out.write(reinterpret_cast<const char*>(&s.z_ev), 4);
      out.write(reinterpret_cast<const char*>(&s.y_foul), 4);
      out.write(reinterpret_cast<const char*>(&s.y_fl), 4);
      out.write(reinterpret_cast<const char*>(s.pi.data()), s.num_cands * 4);
      out.write(reinterpret_cast<const char*>(s.cand_q.data()), s.num_cands * 4);
      out.write(reinterpret_cast<const char*>(s.cand_visits.data()), s.num_cands * 4);
      out.write(reinterpret_cast<const char*>(s.cand_foul.data()), s.num_cands * 4);
      out.write(reinterpret_cast<const char*>(s.cand_fl.data()), s.num_cands * 4);
      out.write(reinterpret_cast<const char*>(s.masks.data()), s.num_cands * 4 * 8);
      out.write(reinterpret_cast<const char*>(s.dense.data()), s.num_cands * DENSE_DIM * 4);
    }
    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "[selfplay " << players << "P] games=" << games
              << " decisions=" << n_rec
              << " foul%=" << std::fixed << std::setprecision(1) << (100.0 * total_fouls / total_hands)
              << " fl%=" << (100.0 * total_fl / total_hands)
              << " time=" << secs << "s -> " << out_path << "\n";
    return 0;
  }

  // Duplicate-deal Arena mode
  std::unique_ptr<AlphaOFCModel> mA, mB;
  SeatSpec spA = parse_spec(weightsA, searchA, simsA, mA, opp_nnA, root_blendA);
  SeatSpec spB = parse_spec(weightsB, searchB, simsB, mB, opp_nnB, root_blendB);

  std::atomic<int> next_pair{0};
  std::mutex mtx;
  double sum_match_a = 0.0, sum_sq_match_a = 0.0, sum_base_a = 0.0;
  int win_sets = 0;
  int a_fouls = 0, b_fouls = 0, a_fl = 0, b_fl = 0;
  double a_roy = 0, b_roy = 0, a_ms = 0;
  int a_moves = 0, a_seats = 0, b_seats = 0;

  auto t0 = std::chrono::steady_clock::now();
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t) {
    pool.emplace_back([&, t]() {
      Rng rng(seed ^ (static_cast<uint64_t>(t + 1) * 0x517cc1b727220a95ULL));
      Card base[52];
      for (int c = 0; c < 52; ++c) base[c] = static_cast<Card>(c);

      double l_match = 0, l_sq = 0, l_base = 0, l_aroy = 0, l_broy = 0, l_ams = 0;
      int l_wins = 0, l_af = 0, l_bf = 0, l_afl = 0, l_bfl = 0, l_amov = 0, l_as = 0, l_bs = 0;

      while (true) {
        int p_idx = next_pair.fetch_add(1);
        if (p_idx >= pairs) break;

        Card decks[4][52];
        for (int h = 0; h < 4; ++h) {
          std::memcpy(decks[h], base, 52);
          shuffle_in_place(decks[h], 52, rng);
        }
        int btn = p_idx % players;
        double set_net_a = 0.0;

        // 2P: 2 legs (A vs B, B vs A). 3P: 3 cyclic seat shifts where A occupies seat 0, 1, 2 against two B seats!
        for (int leg = 0; leg < players; ++leg) {
          SeatSpec specs[3] = {spB, spB, spB};
          specs[leg] = spA;
          Rng leg_rng(seed + static_cast<uint64_t>(p_idx) * 10 + leg);
          SequenceResult res = play_sequence(players, decks, btn, specs, leg_rng, false, 0.0);

          set_net_a += res.total_scores[leg];
          l_base += res.base_scores[leg];
          l_af += res.base_fouls[leg] ? 1 : 0;
          l_afl += res.base_fl[leg] ? 1 : 0;
          l_aroy += res.base_roys[leg];
          l_ams += res.move_ms_sum[leg];
          l_amov += res.move_cnt[leg];
          l_as++;

          for (int s = 0; s < players; ++s) {
            if (s == leg) continue;
            l_bf += res.base_fouls[s] ? 1 : 0;
            l_bfl += res.base_fl[s] ? 1 : 0;
            l_broy += res.base_roys[s];
            l_bs++;
          }
        }
        double norm_set = set_net_a / players; // per-seat average across legs
        l_match += norm_set;
        l_sq += norm_set * norm_set;
        if (set_net_a > 0) l_wins++;
      }

      std::lock_guard<std::mutex> lk(mtx);
      sum_match_a += l_match;
      sum_sq_match_a += l_sq;
      sum_base_a += l_base;
      win_sets += l_wins;
      a_fouls += l_af; b_fouls += l_bf;
      a_fl += l_afl; b_fl += l_bfl;
      a_roy += l_aroy; b_roy += l_broy;
      a_ms += l_ams; a_moves += l_amov;
      a_seats += l_as; b_seats += l_bs;
    });
  }
  for (auto& th : pool) th.join();

  double match_ev = sum_match_a / pairs;
  double var = std::max(0.0, sum_sq_match_a / pairs - match_ev * match_ev);
  double std_err = std::sqrt(var / pairs);
  double base_ev = sum_base_a / a_seats;
  auto t1 = std::chrono::steady_clock::now();
  double secs = std::chrono::duration<double>(t1 - t0).count();

  std::cout << std::fixed << std::setprecision(2);
  std::cout << "[arena " << players << "P] pairs=" << pairs << " (" << a_seats << " hands) "
            << "matchEV=" << (match_ev >= 0 ? "+" : "") << match_ev << " +/- " << std_err
            << " | baseEV=" << (base_ev >= 0 ? "+" : "") << base_ev
            << " | pairsWon=" << win_sets << "/" << pairs
            << " | A_foul=" << (100.0 * a_fouls / a_seats) << "% B_foul=" << (100.0 * b_fouls / b_seats) << "%"
            << " | A_FL=" << (100.0 * a_fl / a_seats) << "% B_FL=" << (100.0 * b_fl / b_seats) << "%"
            << " | A_roy=" << (a_roy / a_seats) << " B_roy=" << (b_roy / b_seats)
            << " | A_ms=" << (a_moves > 0 ? a_ms / a_moves : 0.0)
            << " | elapsed=" << secs << "s\n";
  return 0;
}
