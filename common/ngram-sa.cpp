#include "ngram-sa.h"
#include "log.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <unordered_map>

namespace fs = std::filesystem;

namespace {

constexpr char     NGSA_MAGIC[4] = { 'N', 'G', 'S', 'A' };
constexpr uint32_t NGSA_VERSION  = 1;

struct ngsa_header {
    char     magic[4];
    uint32_t version;
    uint64_t vocab_hash;
    uint64_t corpus_mtime;
    uint64_t corpus_size;
    uint32_t n_tokens;
    uint32_t reserved;
};

static_assert(sizeof(ngsa_header) == 40, "ngsa_header must be 40 bytes");

static inline uint64_t fnv1a_bytes(uint64_t h, const void * data, size_t n) {
    const auto * p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}

static uint64_t file_mtime_sec(const fs::path & p) {
    std::error_code ec;
    auto ft = fs::last_write_time(p, ec);
    if (ec) {
        return 0;
    }
    return (uint64_t) ft.time_since_epoch().count();
}

static bool has_ngsa_magic(const std::string & path) {
    std::ifstream ifs(path, std::ios::binary);
    char m[4] = {};
    return ifs.read(m, 4) && std::memcmp(m, NGSA_MAGIC, 4) == 0;
}

static bool is_skipped_dir(const std::string & name) {
    if (name.empty() || name[0] == '.') {
        return true;
    }
    return name == "node_modules" || name == "__pycache__" || name == "target" ||
           name == "dist" || name.rfind("build", 0) == 0;
}

static bool looks_like_binary(const char * buf, size_t n) {
    const size_t check = std::min<size_t>(n, 4096);
    for (size_t i = 0; i < check; ++i) {
        if (buf[i] == '\0') {
            return true;
        }
    }
    return false;
}

static std::vector<fs::path> collect_corpus_files(const std::string & path, uint64_t & out_mtime, uint64_t & out_size) {
    std::vector<fs::path> files;
    out_mtime = 0;
    out_size  = 0;

    std::error_code ec;
    fs::path root(path);
    if (!fs::exists(root, ec) || ec) {
        return files;
    }
    if (fs::is_regular_file(root, ec)) {
        out_mtime = file_mtime_sec(root);
        out_size  = (uint64_t) fs::file_size(root, ec);
        files.push_back(root);
        return files;
    }
    if (!fs::is_directory(root, ec)) {
        return files;
    }

    constexpr uint64_t max_single_file = 16ULL * 1024ULL * 1024ULL;
    fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec);
    fs::recursive_directory_iterator end;
    for (; !ec && it != end; it.increment(ec)) {
        const auto & entry = *it;
        std::error_code e2;
        if (entry.is_directory(e2)) {
            if (is_skipped_dir(entry.path().filename().string())) {
                it.disable_recursion_pending();
            }
            continue;
        }
        if (!entry.is_regular_file(e2)) {
            continue;
        }
        const uint64_t fsz = (uint64_t) entry.file_size(e2);
        if (e2 || fsz == 0 || fsz > max_single_file) {
            continue;
        }
        const std::string ext = entry.path().extension().string();
        if (ext == ".ngsa" || ext == ".gguf" || ext == ".qbin" || ext == ".qmix" ||
            ext == ".bin"  || ext == ".so"   || ext == ".o"    || ext == ".a"    ||
            ext == ".png"  || ext == ".jpg"  || ext == ".jpeg" || ext == ".pdf"  ||
            ext == ".gz"   || ext == ".xz"   || ext == ".zip"  || ext == ".tar") {
            continue;
        }
        files.push_back(entry.path());
        out_mtime = std::max(out_mtime, file_mtime_sec(entry.path()));
        out_size += fsz;
    }
    std::sort(files.begin(), files.end());
    return files;
}

static void tokenize_into(const llama_vocab * vocab, const char * text, size_t len, std::vector<int32_t> & out) {
    if (len == 0) {
        return;
    }
    // Tokenize in <= 256 KiB chunks so temporary buffer stays small and bounded
    constexpr size_t CHUNK = 256 * 1024;
    std::vector<llama_token> buf;
    for (size_t off = 0; off < len; ) {
        size_t take = std::min(CHUNK, len - off);
        if (off + take < len) {
            // Try to break cleanly on a newline to avoid splitting tokens across chunks
            size_t nl = take;
            while (nl > take / 2 && text[off + nl - 1] != '\n') {
                --nl;
            }
            if (text[off + nl - 1] == '\n') {
                take = nl;
            }
        }
        buf.resize(take + 16);
        int32_t nt = llama_tokenize(vocab, text + off, (int32_t) take, buf.data(), (int32_t) buf.size(), false, false);
        if (nt < 0) {
            buf.resize((size_t) (-nt) + 16);
            nt = llama_tokenize(vocab, text + off, (int32_t) take, buf.data(), (int32_t) buf.size(), false, false);
        }
        if (nt > 0) {
            out.insert(out.end(), buf.begin(), buf.begin() + nt);
        }
        off += take;
    }
}

} // namespace

uint64_t common_ngram_sa_vocab_hash(const llama_vocab * vocab) {
    if (!vocab) {
        return 0;
    }
    uint64_t h = 14695981039346656037ULL;
    const int32_t nv  = llama_vocab_n_tokens(vocab);
    const int32_t bos = llama_vocab_bos(vocab);
    const int32_t eos = llama_vocab_eos(vocab);
    h = fnv1a_bytes(h, &nv,  sizeof(nv));
    h = fnv1a_bytes(h, &bos, sizeof(bos));
    h = fnv1a_bytes(h, &eos, sizeof(eos));

    // Sample 192 token pieces spread across the vocabulary
    const int32_t stride = std::max<int32_t>(1, nv / 192);
    for (int32_t id = 0; id < nv; id += stride) {
        const char * piece = llama_vocab_get_text(vocab, id);
        if (piece) {
            h = fnv1a_bytes(h, &id, sizeof(id));
            h = fnv1a_bytes(h, piece, std::strlen(piece) + 1);
        }
    }
    return h;
}

bool common_ngram_sa_stat_corpus(
        const std::string & path,
        uint64_t & out_mtime,
        uint64_t & out_size,
        bool & out_is_ngsa) {
    out_mtime   = 0;
    out_size    = 0;
    out_is_ngsa = false;
    if (path.empty()) {
        return false;
    }
    std::error_code ec;
    if (!fs::exists(path, ec) || ec) {
        return false;
    }
    if (fs::is_regular_file(path, ec) && has_ngsa_magic(path)) {
        out_is_ngsa = true;
        out_mtime   = file_mtime_sec(path);
        out_size    = (uint64_t) fs::file_size(path, ec);
        return true;
    }
    auto files = collect_corpus_files(path, out_mtime, out_size);
    return !files.empty();
}

// O(N log N) prefix-doubling Suffix Array over reversed `tokens` (zero external deps).
std::shared_ptr<common_ngram_sa_index> common_ngram_sa_index::build_from_tokens(
        std::vector<int32_t> tokens,
        uint64_t vocab_hash,
        uint64_t corpus_mtime,
        uint64_t corpus_size) {
    auto idx = std::make_shared<common_ngram_sa_index>();
    idx->vocab_hash   = vocab_hash;
    idx->corpus_mtime = corpus_mtime;
    idx->corpus_size  = corpus_size;
    idx->tokens       = std::move(tokens);

    const int32_t N = (int32_t) idx->tokens.size();
    if (N <= 0) {
        return idx;
    }

    idx->sa_rev.resize(N);
    if (N == 1) {
        idx->sa_rev[0] = 0;
        return idx;
    }

    auto rev_at = [&](int32_t i) -> int32_t {
        return idx->tokens[N - 1 - i];
    };

    // Initial sort by single reversed token (counting sort when alphabet <= 1M, else std::sort)
    int32_t min_v = rev_at(0), max_v = rev_at(0);
    for (int32_t i = 1; i < N; ++i) {
        int32_t v = rev_at(i);
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }

    std::vector<int32_t> & sa = idx->sa_rev;
    std::vector<int32_t> rk(N), new_rk(N), tmp(N);
    const int64_t span = (int64_t) max_v - (int64_t) min_v + 1;

    if (span > 0 && span <= (1LL << 20)) {
        std::vector<int32_t> cnt((size_t) span, 0);
        for (int32_t i = 0; i < N; ++i) {
            cnt[(size_t) (rev_at(i) - min_v)]++;
        }
        for (int64_t c = 1; c < span; ++c) {
            cnt[(size_t) c] += cnt[(size_t) (c - 1)];
        }
        for (int32_t i = N - 1; i >= 0; --i) {
            sa[--cnt[(size_t) (rev_at(i) - min_v)]] = i;
        }
    } else {
        std::iota(sa.begin(), sa.end(), 0);
        std::sort(sa.begin(), sa.end(), [&](int32_t a, int32_t b) {
            return rev_at(a) < rev_at(b);
        });
    }

    int32_t classes = 1;
    rk[sa[0]] = 1; // 1-based so 0 means out-of-bounds (strictly smaller than any token)
    for (int32_t i = 1; i < N; ++i) {
        if (rev_at(sa[i]) != rev_at(sa[i - 1])) {
            ++classes;
        }
        rk[sa[i]] = classes;
    }

    std::vector<int32_t> cnt;
    for (int32_t step = 1; step < N && classes < N; step <<= 1) {
        // Pass 1: order indices by second key rk[i + step] without counting sort
        int32_t p = 0;
        for (int32_t i = N - step; i < N; ++i) {
            tmp[p++] = i; // second key == 0
        }
        for (int32_t i = 0; i < N; ++i) {
            if (sa[i] >= step) {
                tmp[p++] = sa[i] - step;
            }
        }

        // Pass 2: stable counting sort on first key rk[tmp[i]] in [1..classes]
        cnt.assign((size_t) classes + 1, 0);
        for (int32_t i = 0; i < N; ++i) {
            cnt[rk[tmp[i]]]++;
        }
        for (int32_t c = 1; c <= classes; ++c) {
            cnt[c] += cnt[c - 1];
        }
        for (int32_t i = N - 1; i >= 0; --i) {
            int32_t id = tmp[i];
            sa[--cnt[rk[id]]] = id;
        }

        // Recompute equivalence classes
        new_rk[sa[0]] = 1;
        int32_t new_classes = 1;
        for (int32_t i = 1; i < N; ++i) {
            const int32_t a  = sa[i];
            const int32_t b  = sa[i - 1];
            const int32_t a2 = (a + step < N) ? rk[a + step] : 0;
            const int32_t b2 = (b + step < N) ? rk[b + step] : 0;
            if (rk[a] != rk[b] || a2 != b2) {
                ++new_classes;
            }
            new_rk[a] = new_classes;
        }
        rk.swap(new_rk);
        classes = new_classes;
    }

    return idx;
}

bool common_ngram_sa_index::save(const std::string & path) const {
    if (path.empty()) {
        return false;
    }
    const std::string tmp_path = path + ".tmp." + std::to_string(now_ms());
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            LOG_WRN("%s: failed to open '%s' for writing\n", __func__, tmp_path.c_str());
            return false;
        }
        ngsa_header hdr = {};
        std::memcpy(hdr.magic, NGSA_MAGIC, 4);
        hdr.version      = NGSA_VERSION;
        hdr.vocab_hash   = vocab_hash;
        hdr.corpus_mtime = corpus_mtime;
        hdr.corpus_size  = corpus_size;
        hdr.n_tokens     = (uint32_t) tokens.size();
        hdr.reserved     = 0;

        ofs.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        if (!tokens.empty()) {
            ofs.write(reinterpret_cast<const char *>(tokens.data()), (std::streamsize) (tokens.size() * sizeof(int32_t)));
            ofs.write(reinterpret_cast<const char *>(sa_rev.data()), (std::streamsize) (sa_rev.size() * sizeof(int32_t)));
        }
        if (!ofs.good()) {
            std::error_code ec;
            fs::remove(tmp_path, ec);
            return false;
        }
    }
    std::error_code ec;
    fs::rename(tmp_path, path, ec);
    if (ec) {
        fs::remove(tmp_path, ec);
        return false;
    }
    return true;
}

std::shared_ptr<common_ngram_sa_index> common_ngram_sa_index::load(
        const std::string & path,
        uint64_t expected_vocab_hash,
        uint64_t expected_mtime,
        uint64_t expected_size) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return nullptr;
    }
    ngsa_header hdr = {};
    if (!ifs.read(reinterpret_cast<char *>(&hdr), sizeof(hdr))) {
        return nullptr;
    }
    if (std::memcmp(hdr.magic, NGSA_MAGIC, 4) != 0 || hdr.version != NGSA_VERSION) {
        LOG_WRN("%s: invalid header in '%s'\n", __func__, path.c_str());
        return nullptr;
    }
    if (expected_vocab_hash != 0 && hdr.vocab_hash != 0 && hdr.vocab_hash != expected_vocab_hash) {
        LOG_WRN("%s: vocab mismatch in '%s' (file=0x%016llx, model=0x%016llx) - ignoring cache\n",
                __func__, path.c_str(), (unsigned long long) hdr.vocab_hash, (unsigned long long) expected_vocab_hash);
        return nullptr;
    }
    if (expected_mtime != 0 && hdr.corpus_mtime != expected_mtime) {
        return nullptr;
    }
    if (expected_size != 0 && hdr.corpus_size != expected_size) {
        return nullptr;
    }

    auto idx = std::make_shared<common_ngram_sa_index>();
    idx->vocab_hash   = hdr.vocab_hash;
    idx->corpus_mtime = hdr.corpus_mtime;
    idx->corpus_size  = hdr.corpus_size;
    idx->tokens.resize(hdr.n_tokens);
    idx->sa_rev.resize(hdr.n_tokens);

    if (hdr.n_tokens > 0) {
        const std::streamsize bytes = (std::streamsize) ((size_t) hdr.n_tokens * sizeof(int32_t));
        if (!ifs.read(reinterpret_cast<char *>(idx->tokens.data()), bytes) ||
            !ifs.read(reinterpret_cast<char *>(idx->sa_rev.data()), bytes)) {
            return nullptr;
        }
        for (uint32_t i = 0; i < hdr.n_tokens; ++i) {
            if (idx->sa_rev[i] < 0 || (uint32_t) idx->sa_rev[i] >= hdr.n_tokens) {
                LOG_WRN("%s: corrupt SA entry in '%s'\n", __func__, path.c_str());
                return nullptr;
            }
        }
    }
    return idx;
}

int32_t common_ngram_sa_index::draft(
        const llama_token * hist, size_t n_hist,
        const llama_token * tail, size_t n_tail,
        const common_ngram_sa_config & cfg,
        std::vector<llama_token> & out,
        int32_t n_max_override) const {
    const int32_t N = (int32_t) tokens.size();
    const size_t total_ctx = n_hist + n_tail;
    if (N < 2 || total_ctx == 0) {
        return 0;
    }

    const int32_t n_max = (n_max_override > 0) ? std::min(cfg.n_max, n_max_override) : cfg.n_max;
    const int32_t n_min = std::max<int32_t>(1, cfg.n_min);
    if (n_max < n_min) {
        return 0;
    }

    const int32_t min_unique = std::max<int32_t>(1, cfg.n_match);
    const int32_t min_freq   = std::max<int32_t>(1, std::min(min_unique, std::max<int32_t>(4, min_unique - 2)));
    const int32_t max_q      = (int32_t) std::min<size_t>(total_ctx, 64);

    auto ctx_rev = [&](int32_t d) -> llama_token {
        if ((size_t) d < n_tail) {
            return tail[n_tail - 1 - (size_t) d];
        }
        return hist[n_hist - 1 - ((size_t) d - n_tail)];
    };

    auto rev_sym = [&](int32_t rev_pos, int32_t d) -> int32_t {
        const int32_t p = rev_pos + d;
        if (p >= N) {
            return -2; // sentinel strictly smaller than LLAMA_TOKEN_NULL (-1) and all valid tokens (>= 0)
        }
        return tokens[N - 1 - p];
    };

    // Incremental interval narrowing on reversed SA for match lengths L = 1..max_q
    struct Range { int32_t lo; int32_t hi; };
    Range ranges[65];
    int32_t L_max = 0;
    int32_t lo = 0, hi = N;

    for (int32_t d = 0; d < max_q; ++d) {
        const int32_t q = (int32_t) ctx_rev(d);
        if (q < 0) {
            break;
        }
        // lower_bound in [lo, hi)
        int32_t l = lo, r = hi;
        while (l < r) {
            int32_t m = l + ((r - l) >> 1);
            if (rev_sym(sa_rev[m], d) < q) {
                l = m + 1;
            } else {
                r = m;
            }
        }
        const int32_t new_lo = l;

        // upper_bound in [new_lo, hi)
        l = new_lo; r = hi;
        while (l < r) {
            int32_t m = l + ((r - l) >> 1);
            if (rev_sym(sa_rev[m], d) <= q) {
                l = m + 1;
            } else {
                r = m;
            }
        }
        const int32_t new_hi = l;

        if (new_lo >= new_hi) {
            break;
        }
        lo = new_lo;
        hi = new_hi;
        L_max = d + 1;
        ranges[L_max] = { lo, hi };
    }

    if (L_max < min_freq) {
        return 0;
    }

    // Try from longest exact suffix down to min_freq until we obtain >= n_min high-confidence draft tokens
    std::vector<int32_t> cands;
    std::vector<llama_token> draft_tmp;
    std::vector<std::pair<llama_token, int32_t>> counts;
    cands.reserve(64);
    draft_tmp.reserve((size_t) n_max);

    for (int32_t L = L_max; L >= min_freq; --L) {
        const int32_t rlo = ranges[L].lo;
        const int32_t rhi = ranges[L].hi;
        const int32_t cnt = rhi - rlo;

        if (cnt == 1 && L < min_unique) {
            continue;
        }
        if (cnt > 1 && L < min_unique && cnt < cfg.min_hits) {
            continue;
        }

        // Gather up to 64 evenly spaced forward positions with a valid continuation token
        cands.clear();
        constexpr int32_t MAX_SAMPLE = 64;
        if (cnt <= MAX_SAMPLE) {
            for (int32_t k = rlo; k < rhi; ++k) {
                const int32_t fwd = (N - 1) - sa_rev[k];
                if (fwd + 1 < N && tokens[fwd + 1] >= 0) {
                    cands.push_back(fwd);
                }
            }
        } else {
            for (int32_t s = 0; s < MAX_SAMPLE; ++s) {
                const int32_t k   = rlo + (int32_t) (((int64_t) s * cnt) / MAX_SAMPLE);
                const int32_t fwd = (N - 1) - sa_rev[k];
                if (fwd + 1 < N && tokens[fwd + 1] >= 0) {
                    cands.push_back(fwd);
                }
            }
        }

        if (cands.empty()) {
            continue;
        }

        draft_tmp.clear();
        if (cands.size() == 1) {
            if (L < min_unique) {
                continue;
            }
            const int32_t fwd = cands[0];
            for (int32_t step = 1; step <= n_max; ++step) {
                if (fwd + step >= N || tokens[fwd + step] < 0) {
                    break;
                }
                draft_tmp.push_back(tokens[fwd + step]);
            }
        } else {
            for (int32_t step = 1; step <= n_max && !cands.empty(); ++step) {
                counts.clear();
                int32_t total_valid = 0;
                for (int32_t fwd : cands) {
                    if (fwd + step >= N) {
                        continue;
                    }
                    const llama_token tk = tokens[fwd + step];
                    if (tk < 0) {
                        continue;
                    }
                    ++total_valid;
                    bool found = false;
                    for (auto & kv : counts) {
                        if (kv.first == tk) {
                            kv.second++;
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        counts.emplace_back(tk, 1);
                    }
                }
                if (total_valid == 0) {
                    break;
                }
                llama_token best_tok = LLAMA_TOKEN_NULL;
                int32_t     best_cnt = 0;
                for (const auto & kv : counts) {
                    if (kv.second > best_cnt) {
                        best_cnt = kv.second;
                        best_tok = kv.first;
                    }
                }

                // Consensus gate: stricter on short matches (L < min_unique), relaxed once effective prefix >= min_unique
                const int32_t eff_L = L + step - 1;
                if (eff_L < min_unique) {
                    if (total_valid < cfg.min_hits || best_cnt * 100 < cfg.min_agree * total_valid) {
                        break;
                    }
                } else if (total_valid > 1 && best_cnt * 100 < 50 * total_valid) {
                    break;
                }

                draft_tmp.push_back(best_tok);

                // Filter candidates agreeing with best_tok
                size_t keep = 0;
                for (size_t i = 0; i < cands.size(); ++i) {
                    const int32_t fwd = cands[i];
                    if (fwd + step < N && tokens[fwd + step] == best_tok) {
                        cands[keep++] = fwd;
                    }
                }
                cands.resize(keep);
            }
        }

        if ((int32_t) draft_tmp.size() >= n_min) {
            out.insert(out.end(), draft_tmp.begin(), draft_tmp.end());
            return L;
        }
    }

    return 0;
}

std::shared_ptr<common_ngram_sa_index> common_ngram_sa_build_from_path(
        const llama_vocab * vocab,
        const common_ngram_sa_config & cfg) {
    if (cfg.corpus_path.empty()) {
        return nullptr;
    }

    const int64_t t0 = now_ms();
    const uint64_t vhash = common_ngram_sa_vocab_hash(vocab);

    uint64_t mtime = 0, total_size = 0;
    bool is_ngsa = false;
    if (!common_ngram_sa_stat_corpus(cfg.corpus_path, mtime, total_size, is_ngsa)) {
        LOG_WRN("%s: corpus path '%s' not found or empty\n", __func__, cfg.corpus_path.c_str());
        return nullptr;
    }

    if (is_ngsa) {
        auto idx = common_ngram_sa_index::load(cfg.corpus_path, vhash);
        if (idx) {
            LOG_INF("%s: loaded prebuilt .ngsa '%s' (%zu tokens, %.2f MiB) in %lld ms\n",
                    __func__, cfg.corpus_path.c_str(), idx->size(),
                    (double) idx->size_bytes() / (1024.0 * 1024.0), (long long) (now_ms() - t0));
        }
        return idx;
    }

    // Try matching disk cache first
    if (!cfg.cache_path.empty()) {
        auto cached = common_ngram_sa_index::load(cfg.cache_path, vhash, mtime, total_size);
        if (cached) {
            LOG_INF("%s: loaded cached .ngsa '%s' (%zu tokens, %.2f MiB) in %lld ms\n",
                    __func__, cfg.cache_path.c_str(), cached->size(),
                    (double) cached->size_bytes() / (1024.0 * 1024.0), (long long) (now_ms() - t0));
            return cached;
        }
    }

    if (!vocab) {
        LOG_ERR("%s: vocab is null; cannot tokenize corpus '%s'\n", __func__, cfg.corpus_path.c_str());
        return nullptr;
    }

    uint64_t f_mtime = 0, f_size = 0;
    auto files = collect_corpus_files(cfg.corpus_path, f_mtime, f_size);
    if (files.empty()) {
        return nullptr;
    }

    const size_t max_toks = (size_t) std::max<int32_t>(1024, cfg.max_tokens);
    std::vector<int32_t> all_tokens;
    all_tokens.reserve(std::min<size_t>(max_toks, (size_t) (f_size / 3 + 1024)));

    size_t n_files_used = 0;
    for (const auto & fp : files) {
        std::ifstream ifs(fp, std::ios::binary | std::ios::ate);
        if (!ifs) {
            continue;
        }
        const int64_t fsz = (int64_t) ifs.tellg();
        if (fsz <= 0) {
            continue;
        }

        // For a single large growing log file, read the most recent tail window (~5 bytes/token)
        int64_t read_off = 0;
        int64_t read_len = fsz;
        if (files.size() == 1) {
            const int64_t max_bytes = (int64_t) max_toks * 5LL;
            if (fsz > max_bytes) {
                read_off = fsz - max_bytes;
                read_len = max_bytes;
            }
        }
        ifs.seekg(read_off);
        std::string content((size_t) read_len, '\0');
        if (!ifs.read(content.data(), read_len)) {
            continue;
        }
        if (looks_like_binary(content.data(), content.size())) {
            continue;
        }
        if (read_off > 0) {
            // Advance past partial UTF-8/line at tail boundary
            size_t nl = content.find('\n');
            if (nl != std::string::npos && nl + 1 < content.size()) {
                content.erase(0, nl + 1);
            }
        }

        if (!all_tokens.empty() && all_tokens.back() != LLAMA_TOKEN_NULL) {
            all_tokens.push_back(LLAMA_TOKEN_NULL);
        }
        tokenize_into(vocab, content.data(), content.size(), all_tokens);
        ++n_files_used;

        if (all_tokens.size() >= max_toks) {
            if (files.size() == 1) {
                // Keep the newest `max_toks` tokens for a single growing file
                all_tokens.erase(all_tokens.begin(), all_tokens.end() - (ptrdiff_t) max_toks);
            } else {
                all_tokens.resize(max_toks);
            }
            break;
        }
    }

    auto idx = common_ngram_sa_index::build_from_tokens(std::move(all_tokens), vhash, f_mtime, f_size);
    const int64_t dt = now_ms() - t0;
    LOG_INF("%s: indexed %zu tokens from %zu file(s) in '%s' (%.2f MiB SA) in %lld ms\n",
            __func__, idx->size(), n_files_used, cfg.corpus_path.c_str(),
            (double) idx->size_bytes() / (1024.0 * 1024.0), (long long) dt);

    if (!cfg.cache_path.empty() && !idx->empty()) {
        if (idx->save(cfg.cache_path)) {
            LOG_INF("%s: saved .ngsa cache to '%s'\n", __func__, cfg.cache_path.c_str());
        }
    }
    return idx;
}

common_ngram_sa_store::common_ngram_sa_store(const llama_vocab * vocab, const common_ngram_sa_config & cfg)
    : config(cfg), vocab(vocab) {
    reload_now();
    last_check_ms.store(now_ms(), std::memory_order_relaxed);
}

common_ngram_sa_store::~common_ngram_sa_store() {
    stopping.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> rlock(reload_mtx);
    if (reload_thread.joinable()) {
        reload_thread.join();
    }
}

bool common_ngram_sa_store::reload_now() {
    uint64_t mtime = 0, sz = 0;
    bool is_ngsa = false;
    if (!common_ngram_sa_stat_corpus(config.corpus_path, mtime, sz, is_ngsa)) {
        return false;
    }
    auto fresh = common_ngram_sa_build_from_path(vocab, config);
    if (!fresh) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mtx);
    cur_idx    = std::move(fresh);
    last_mtime = mtime;
    last_size  = sz;
    return true;
}

std::shared_ptr<const common_ngram_sa_index> common_ngram_sa_store::get_index() {
    if (config.reload_sec > 0 && !stopping.load(std::memory_order_acquire)) {
        const int64_t now = now_ms();
        int64_t prev = last_check_ms.load(std::memory_order_relaxed);
        if (now - prev >= (int64_t) config.reload_sec * 1000LL &&
            last_check_ms.compare_exchange_strong(prev, now, std::memory_order_relaxed)) {
            uint64_t cur_m = 0, cur_s = 0;
            bool is_ngsa = false;
            if (common_ngram_sa_stat_corpus(config.corpus_path, cur_m, cur_s, is_ngsa)) {
                bool changed = false;
                {
                    std::lock_guard<std::mutex> lock(mtx);
                    changed = (cur_m != last_mtime || cur_s != last_size);
                }
                if (changed && !reloading.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> rlock(reload_mtx);
                    if (!stopping.load(std::memory_order_acquire)) {
                        if (reload_thread.joinable()) {
                            reload_thread.join();
                        }
                        reload_thread = std::thread([this, cur_m, cur_s]() {
                            if (!stopping.load(std::memory_order_acquire)) {
                                auto fresh = common_ngram_sa_build_from_path(vocab, config);
                                if (fresh && !stopping.load(std::memory_order_acquire)) {
                                    std::lock_guard<std::mutex> lock(mtx);
                                    cur_idx    = std::move(fresh);
                                    last_mtime = cur_m;
                                    last_size  = cur_s;
                                }
                            }
                            reloading.store(false, std::memory_order_release);
                        });
                    } else {
                        reloading.store(false, std::memory_order_release);
                    }
                }
            }
        }
    }

    std::lock_guard<std::mutex> lock(mtx);
    return cur_idx;
}
