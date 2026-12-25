#pragma once

#include "llama.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

//
// common_ngram_sa:
// Compact, shared read-only Suffix Array (8 bytes/token) for external-corpus
// speculative decoding (`--spec-type ngram-sa --spec-ngram-corpus <path>`).
//
// Features:
//  - Builds an O(N log N) Suffix Array over reversed corpus tokens so variable-length
//    longest-suffix lookup runs in a single incremental interval-narrowing pass (~200 ns).
//  - Accepts a single text/code file (tail-windowed when > max_tokens), a directory tree,
//    or a prebuilt binary `.ngsa` file directly.
//  - Optional vocab-fingerprinted `.ngsa` disk cache for instant startup.
//  - Optional zero-downtime background `mtime` hot-reload via atomic shared_ptr swap.
//

struct common_ngram_sa_config {
    std::string corpus_path;         // file, directory, or prebuilt .ngsa file
    std::string cache_path;          // optional .ngsa cache path
    int32_t     n_match    = 6;      // min exact match length for unique hit
    int32_t     n_max      = 8;      // max tokens to draft
    int32_t     n_min      = 2;      // min tokens to draft
    int32_t     min_hits   = 2;      // min occurrences for shorter (n_match - 2) hits
    int32_t     min_agree  = 75;     // min consensus % (0..100) on multi-hit matches
    int32_t     max_tokens = 4000000;// max corpus tokens to index (~32 MB SA)
    int32_t     reload_sec = 10;     // hot-reload mtime check period (0 = disabled)
    bool        extend     = false;  // also chain-extend shorter drafts from other speculators
};

// Immutable Suffix Array snapshot (safe for lock-free concurrent reads across slots).
struct common_ngram_sa_index {
    uint64_t             vocab_hash   = 0;
    uint64_t             corpus_mtime = 0;
    uint64_t             corpus_size  = 0;
    std::vector<int32_t> tokens; // forward corpus tokens (LLAMA_TOKEN_NULL separates docs)
    std::vector<int32_t> sa_rev; // suffix array of reversed `tokens`

    size_t size() const { return tokens.size(); }
    size_t size_bytes() const { return (tokens.size() + sa_rev.size()) * sizeof(int32_t); }
    bool   empty() const { return tokens.empty(); }

    // Build suffix array from an already-tokenized forward sequence (`LLAMA_TOKEN_NULL` separates docs).
    static std::shared_ptr<common_ngram_sa_index> build_from_tokens(
            std::vector<int32_t> tokens,
            uint64_t vocab_hash,
            uint64_t corpus_mtime = 0,
            uint64_t corpus_size  = 0);

    // Save / load compact `.ngsa` binary format (vocab-checked).
    bool save(const std::string & path) const;
    static std::shared_ptr<common_ngram_sa_index> load(
            const std::string & path,
            uint64_t expected_vocab_hash,
            uint64_t expected_mtime = 0,
            uint64_t expected_size  = 0);

    // Draft continuation tokens given history `hist` followed by `tail` (e.g. `{id_last}` or `{id_last, d0, ...}`).
    // Appends up to `n_max_override > 0 ? min(cfg.n_max, n_max_override) : cfg.n_max` tokens into `out`.
    // Returns matched prefix length L (0 if no match satisfied thresholds).
    int32_t draft(
            const llama_token * hist, size_t n_hist,
            const llama_token * tail, size_t n_tail,
            const common_ngram_sa_config & cfg,
            std::vector<llama_token> & out,
            int32_t n_max_override = -1) const;
};

// Compute a fast deterministic 64-bit fingerprint of a llama_vocab (prevents cross-model `.ngsa` mismatch).
uint64_t common_ngram_sa_vocab_hash(const llama_vocab * vocab);

// Scan corpus path (file or directory) for aggregate (max_mtime_sec, total_bytes, is_prebuilt_ngsa).
bool common_ngram_sa_stat_corpus(
        const std::string & path,
        uint64_t & out_mtime,
        uint64_t & out_size,
        bool & out_is_ngsa);

// Build (or load cached) Suffix Array index from a corpus path using `vocab`.
std::shared_ptr<common_ngram_sa_index> common_ngram_sa_build_from_path(
        const llama_vocab * vocab,
        const common_ngram_sa_config & cfg);

// Thread-safe holder with optional background mtime hot-reload.
struct common_ngram_sa_store {
    common_ngram_sa_config config;
    const llama_vocab *    vocab = nullptr;

    explicit common_ngram_sa_store(const llama_vocab * vocab, const common_ngram_sa_config & cfg);
    ~common_ngram_sa_store();

    common_ngram_sa_store(const common_ngram_sa_store &) = delete;
    common_ngram_sa_store & operator=(const common_ngram_sa_store &) = delete;

    // Return current immutable snapshot (triggers non-blocking background reload if mtime changed).
    std::shared_ptr<const common_ngram_sa_index> get_index();

    // Synchronous reload (useful for tests or manual refresh).
    bool reload_now();

private:
    mutable std::mutex                           mtx;
    std::mutex                                   reload_mtx;
    std::shared_ptr<const common_ngram_sa_index> cur_idx;
    uint64_t                                     last_mtime = 0;
    uint64_t                                     last_size  = 0;
    std::atomic<int64_t>                         last_check_ms{0};
    std::atomic<bool>                            reloading{false};
    std::atomic<bool>                            stopping{false};
    std::thread                                  reload_thread;
};
