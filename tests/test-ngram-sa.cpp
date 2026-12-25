#include "ngram-sa.h"
#include "common.h"
#include "speculative.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

namespace fs = std::filesystem;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

static void test_sa_sorted_and_unique_match() {
    // Two documents separated by LLAMA_TOKEN_NULL (-1)
    std::vector<int32_t> corpus = {
        10, 20, 30, 40, 50, 60, 70, 80, 90, 100,
        LLAMA_TOKEN_NULL,
        10, 20, 30, 40, 50, 61, 71, 81, 91, 101,
        LLAMA_TOKEN_NULL,
        1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13
    };
    const int32_t N = (int32_t) corpus.size();
    auto idx = common_ngram_sa_index::build_from_tokens(corpus, 0x123456789abcdef0ULL, 111, 222);
    CHECK(idx && (int32_t) idx->size() == N);

    // Brute-force verify reversed SA is strictly sorted lexicographically
    auto rev_at = [&](int32_t p) -> int32_t { return idx->tokens[N - 1 - p]; };
    for (int32_t i = 1; i < N; ++i) {
        int32_t a = idx->sa_rev[i - 1];
        int32_t b = idx->sa_rev[i];
        CHECK(a >= 0 && a < N && b >= 0 && b < N && a != b);
        int32_t d = 0;
        while (a + d < N && b + d < N && rev_at(a + d) == rev_at(b + d)) {
            ++d;
        }
        int32_t va = (a + d < N) ? rev_at(a + d) : -2;
        int32_t vb = (b + d < N) ? rev_at(b + d) : -2;
        CHECK(va < vb);
    }

    common_ngram_sa_config cfg;
    cfg.n_match = 6;
    cfg.n_max   = 8;
    cfg.n_min   = 2;

    // 1) Unique 6-token match -> drafts [70, 80, 90, 100] and stops cleanly at LLAMA_TOKEN_NULL
    {
        std::vector<llama_token> hist = { 999, 10, 20, 30, 40, 50 };
        llama_token last = 60;
        std::vector<llama_token> out;
        int32_t L = idx->draft(hist.data(), hist.size(), &last, 1, cfg, out);
        CHECK(L == 6);
        CHECK(out == (std::vector<llama_token>{ 70, 80, 90, 100 }));
    }

    // 2) Unique 6-token match on second doc -> drafts [71, 81, 91, 101]
    {
        std::vector<llama_token> hist = { 10, 20, 30, 40, 50 };
        llama_token last = 61;
        std::vector<llama_token> out;
        int32_t L = idx->draft(hist.data(), hist.size(), &last, 1, cfg, out);
        CHECK(L == 6);
        CHECK(out == (std::vector<llama_token>{ 71, 81, 91, 101 }));
    }

    // 3) Ambiguous 5-token prefix [10,20,30,40,50] has 50/50 split (60 vs 61) -> must abstain!
    {
        std::vector<llama_token> hist = { 10, 20, 30, 40 };
        llama_token last = 50;
        std::vector<llama_token> out;
        int32_t L = idx->draft(hist.data(), hist.size(), &last, 1, cfg, out);
        CHECK(L == 0 && out.empty());
    }

    // 4) Tail chaining (simulating MTP predicting token 60 -> SA extends [70, 80, 90, 100])
    {
        std::vector<llama_token> hist = { 10, 20, 30, 40 };
        std::vector<llama_token> tail = { 50, 60 };
        std::vector<llama_token> out;
        int32_t L = idx->draft(hist.data(), hist.size(), tail.data(), tail.size(), cfg, out, 3);
        CHECK(L == 6);
        CHECK(out == (std::vector<llama_token>{ 70, 80, 90 }));
    }

    std::printf("[PASS] test_sa_sorted_and_unique_match\n");
}

static void test_consensus_voting() {
    // 4-token prefix [100, 101, 102, 103] followed 4 times by [200, 201, 202] and 1 time by [999, 998, 997] (80% >= 75%)
    std::vector<int32_t> corpus;
    for (int i = 0; i < 4; ++i) {
        corpus.insert(corpus.end(), { 100, 101, 102, 103, 200, 201, 202, LLAMA_TOKEN_NULL });
    }
    corpus.insert(corpus.end(), { 100, 101, 102, 103, 999, 998, 997, LLAMA_TOKEN_NULL });

    auto idx = common_ngram_sa_index::build_from_tokens(corpus, 42);
    common_ngram_sa_config cfg;
    cfg.n_match   = 6; // so min_freq = 4
    cfg.min_hits  = 2;
    cfg.min_agree = 75;
    cfg.n_min     = 2;
    cfg.n_max     = 6;

    std::vector<llama_token> hist = { 100, 101, 102 };
    llama_token last = 103;
    std::vector<llama_token> out;
    int32_t L = idx->draft(hist.data(), hist.size(), &last, 1, cfg, out);
    CHECK(L == 4);
    CHECK(out == (std::vector<llama_token>{ 200, 201, 202 }));

    // If threshold raised to 85%, 80% consensus must abstain
    cfg.min_agree = 85;
    out.clear();
    L = idx->draft(hist.data(), hist.size(), &last, 1, cfg, out);
    CHECK(L == 0 && out.empty());

    std::printf("[PASS] test_consensus_voting\n");
}

static void test_save_load_and_vocab_guard() {
    std::vector<int32_t> corpus = { 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 };
    auto idx = common_ngram_sa_index::build_from_tokens(corpus, 0xCAFEBABEULL, 12345, 67890);
    const std::string p = (fs::temp_directory_path() / "test_ngram_sa_unit.ngsa").string();
    CHECK(idx->save(p));

    // Exact vocab + mtime + size match succeeds
    auto ok = common_ngram_sa_index::load(p, 0xCAFEBABEULL, 12345, 67890);
    CHECK(ok && ok->tokens == idx->tokens && ok->sa_rev == idx->sa_rev);

    // Wrong vocab hash is rejected
    auto bad_vocab = common_ngram_sa_index::load(p, 0xDEADBEEFULL, 12345, 67890);
    CHECK(bad_vocab == nullptr);

    // Stale mtime is rejected
    auto stale = common_ngram_sa_index::load(p, 0xCAFEBABEULL, 99999, 67890);
    CHECK(stale == nullptr);

    // Prebuilt .ngsa load via store (without vocab) + hot-reload test
    common_ngram_sa_config cfg;
    cfg.corpus_path = p;
    cfg.reload_sec  = 0;
    common_ngram_sa_store store(nullptr, cfg);
    auto loaded = store.get_index();
    CHECK(loaded && loaded->size() == corpus.size());

    // Update .ngsa on disk and reload
    std::vector<int32_t> corpus2 = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 99, 100 };
    auto idx2 = common_ngram_sa_index::build_from_tokens(corpus2, 0xCAFEBABEULL, 22222, 77777);
    CHECK(idx2->save(p));
    CHECK(store.reload_now());
    auto loaded2 = store.get_index();
    CHECK(loaded2 && loaded2->size() == corpus2.size());

    fs::remove(p);
    std::printf("[PASS] test_save_load_and_vocab_guard\n");
}

static void test_scale_1m_benchmark() {
    // Build & query 1,000,000 tokens (mimicking Zipfian real-world text/code corpus + planted patterns)
    constexpr int32_t N = 1000000;
    std::mt19937 rng(2026);
    std::vector<int32_t> corpus(N);
    for (int32_t i = 0; i < N; ++i) {
        // Skewed vocab with occasional rare tokens
        int32_t r = (int32_t) (rng() % 100);
        corpus[i] = (r < 70) ? (int32_t) (rng() % 2000) : (int32_t) (rng() % 150000);
    }
    // Plant a unique 14-token pattern in the middle
    std::vector<int32_t> needle = { 50001, 50002, 50003, 50004, 50005, 50006, 50007, 50008, 50009, 50010, 50011, 50012, 50013, 50014 };
    for (size_t i = 0; i < needle.size(); ++i) {
        corpus[500000 + i] = needle[i];
    }

    auto t0 = std::chrono::steady_clock::now();
    auto idx = common_ngram_sa_index::build_from_tokens(std::move(corpus), 0x1111ULL);
    double build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    common_ngram_sa_config cfg;
    cfg.n_match = 6;
    cfg.n_max   = 8;
    cfg.n_min   = 2;

    std::vector<llama_token> hist = { 50001, 50002, 50003, 50004, 50005 };
    llama_token last = 50006;
    std::vector<llama_token> out;

    constexpr int ITERS = 10000;
    auto q0 = std::chrono::steady_clock::now();
    for (int it = 0; it < ITERS; ++it) {
        out.clear();
        int32_t L = idx->draft(hist.data(), hist.size(), &last, 1, cfg, out);
        CHECK(L == 6 && out.size() == 8 && out[0] == 50007 && out[7] == 50014);
    }
    double query_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - q0).count() / ITERS;

    std::printf("[PASS] test_scale_1m_benchmark: N=%d (%.2f MiB SA) | build=%.1f ms | query=%.0f ns\n",
                N, (double) idx->size_bytes() / (1024.0 * 1024.0), build_ms, query_ns);
}

static void test_real_vocab_txt_and_reload(const std::string & vocab_gguf) {
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(vocab_gguf.c_str(), mp);
    CHECK(model != nullptr);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    CHECK(vocab != nullptr);

    const uint64_t vh = common_ngram_sa_vocab_hash(vocab);
    CHECK(vh != 0);

    const fs::path tmp_dir = fs::temp_directory_path() / "test_ngram_sa_real_vocab";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);
    const std::string corpus_file = (tmp_dir / "user_corpus.txt").string();
    const std::string cache_file  = (tmp_dir / "user_corpus.ngsa").string();

    {
        std::ofstream ofs(corpus_file);
        ofs << "Launch command: /home/phh/ML/NemoChonk-Nano-95B-A7B-Preview-JointRCO-22G.gguf --reasoning-effort low\n";
        ofs << "def compute_knapsack(budget_mib, tensors):\n    return solve_dp(budget_mib, tensors)\n";
    }

    common_ngram_sa_config cfg;
    cfg.corpus_path = corpus_file;
    cfg.cache_path  = cache_file;
    cfg.n_match     = 5;
    cfg.n_max       = 12;
    cfg.n_min       = 2;
    cfg.reload_sec  = 0;

    common_ngram_sa_store store(vocab, cfg);
    auto idx = store.get_index();
    CHECK(idx && !idx->empty());
    CHECK(fs::exists(cache_file));

    auto tok_str = [&](const std::string & s) {
        std::vector<llama_token> t(s.size() + 16);
        int32_t n = llama_tokenize(vocab, s.c_str(), (int32_t) s.size(), t.data(), (int32_t) t.size(), false, false);
        CHECK(n > 0);
        t.resize((size_t) n);
        return t;
    };
    auto detok = [&](const std::vector<llama_token> & toks) {
        std::string res;
        char buf[256];
        for (llama_token tk : toks) {
            int32_t n = llama_token_to_piece(vocab, tk, buf, sizeof(buf), 0, false);
            if (n > 0) res.append(buf, (size_t) n);
        }
        return res;
    };

    // Query prefix of our model path -> should draft "-JointRCO-22G.gguf..."
    auto q1 = tok_str("/home/phh/ML/NemoChonk-Nano-95B-A7B-Preview");
    std::vector<llama_token> out;
    int32_t L = idx->draft(q1.data(), q1.size() - 1, &q1.back(), 1, cfg, out);
    std::string drafted = detok(out);
    CHECK(L >= 5 && drafted.find("JointRCO-22G.gguf") != std::string::npos);

    // Append new user snippet and hot-reload
    {
        std::ofstream ofs(corpus_file, std::ios::app);
        ofs << "Custom endpoint: http://127.0.0.1:8080/v1/chat/completions --spec-type ngram-sa,draft-dfly2\n";
    }
    CHECK(store.reload_now());
    auto idx2 = store.get_index();
    auto q2 = tok_str("Custom endpoint: http://127.0.0.1:8080/v1/chat");
    out.clear();
    L = idx2->draft(q2.data(), q2.size() - 1, &q2.back(), 1, cfg, out);
    std::string drafted2 = detok(out);
    CHECK(L >= 5 && drafted2.find("completions") != std::string::npos);

    // Re-loading via cache_path hits cached .ngsa cleanly
    auto idx_cached = common_ngram_sa_build_from_path(vocab, cfg);
    CHECK(idx_cached && idx_cached->size() == idx2->size());

    fs::remove_all(tmp_dir, ec);
    llama_model_free(model);
    std::printf("[PASS] test_real_vocab_txt_and_reload (drafted='%s' | reloaded='%s')\n",
                drafted.c_str(), drafted2.c_str());
}

int main(int argc, char ** argv) {
    CHECK(common_speculative_type_from_name("ngram-sa") == COMMON_SPECULATIVE_TYPE_NGRAM_SA);
    CHECK(common_speculative_type_to_str(COMMON_SPECULATIVE_TYPE_NGRAM_SA) == "ngram-sa");

    test_sa_sorted_and_unique_match();
    test_consensus_voting();
    test_save_load_and_vocab_guard();
    test_scale_1m_benchmark();
    if (argc > 1 && fs::exists(argv[1])) {
        test_real_vocab_txt_and_reload(argv[1]);
    }
    std::printf("ALL NGRAM-SA TESTS PASSED!\n");
    return 0;
}
