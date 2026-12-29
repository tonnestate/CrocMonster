// CrocMonster native inference boundary (TC-006, 2026-12-29): a thin C ABI over the patched llama.cpp build
// (/root/q4/ext/bitnet-croc, VDOT kernels + batch-invariant flash attention + expert prefetch via libcrocpf).
// Rust (tools/llm.rs) loads this library in-process: no server, no HTTP. Plain C types only, so the Rust side never
// mirrors llama.cpp struct layouts.
#include "llama.h"
#include <cstring>
#include <vector>

struct cm { llama_model * m; llama_context * c; const llama_vocab * v; int n_batch; int n_vocab; };

extern "C" {

cm * cm_load(const char * path, int n_ctx, int n_threads, int n_batch) {
    llama_backend_init();
    auto mp = llama_model_default_params();
    llama_model * m = llama_model_load_from_file(path, mp);
    if (!m) return nullptr;
    auto cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_batch; cp.n_ubatch = n_batch; cp.n_seq_max = 1;
    cp.n_threads = n_threads; cp.n_threads_batch = n_threads; cp.no_perf = false;
    llama_context * c = llama_init_from_model(m, cp);
    if (!c) { llama_model_free(m); return nullptr; }
    const llama_vocab * v = llama_model_get_vocab(m);
    return new cm{m, c, v, n_batch, llama_vocab_n_tokens(v)};
}

void cm_free(cm * h) { if (!h) return; llama_free(h->c); llama_model_free(h->m); delete h; }

int cm_n_vocab(cm * h) { return h->n_vocab; }

// real Qwen tokenizer; returns the token count (negative = -needed capacity)
int cm_tokenize(cm * h, const char * txt, int len, int32_t * out, int cap, int special) {
    return llama_tokenize(h->v, txt, len, out, cap, false, special != 0);
}

int cm_piece(cm * h, int32_t tok, char * buf, int cap) { return llama_token_to_piece(h->v, tok, buf, cap, 0, true); }

int cm_is_eog(cm * h, int32_t tok) { return llama_vocab_is_eog(h->v, tok) ? 1 : 0; }

// evaluate tokens after the current memory position; logits of the last token stay available. 0 = ok.
int cm_eval(cm * h, const int32_t * toks, int n) {
    for (int i = 0; i < n; i += h->n_batch) {
        int k = n - i < h->n_batch ? n - i : h->n_batch;
        llama_batch b = llama_batch_get_one(const_cast<int32_t *>(toks + i), k);
        int r = llama_decode(h->c, b);
        if (r != 0) return r;
    }
    return 0;
}

const float * cm_logits(cm * h) { return llama_get_logits_ith(h->c, -1); }

void cm_clear(cm * h) { llama_memory_clear(llama_get_memory(h->c), true); }

// drop positions >= p0 (exact for attention; recurrent layers refuse partial removal -> returns 0, caller restores a state)
int cm_seq_rm(cm * h, int p0) { return llama_memory_seq_rm(llama_get_memory(h->c), 0, p0, -1) ? 1 : 0; }

int cm_pos_max(cm * h) { return llama_memory_seq_pos_max(llama_get_memory(h->c), 0); }

// full sequence state (KV + recurrent), model- and position-bound; restored only into the same model/context shape
size_t cm_state_size(cm * h) { return llama_state_seq_get_size(h->c, 0); }
size_t cm_state_get(cm * h, uint8_t * dst, size_t n) { return llama_state_seq_get_data(h->c, dst, n, 0); }
size_t cm_state_set(cm * h, const uint8_t * src, size_t n) { cm_clear(h); return llama_state_seq_set_data(h->c, src, n, 0); }

// grammar-constrained greedy sampler (GBNF; nullptr/empty = plain greedy)
llama_sampler * cm_sampler(cm * h, const char * gbnf) {
    llama_sampler * ch = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (gbnf && *gbnf) {
        llama_sampler * g = llama_sampler_init_grammar(h->v, gbnf, "root");
        if (!g) { llama_sampler_free(ch); return nullptr; }
        llama_sampler_chain_add(ch, g);
    }
    llama_sampler_chain_add(ch, llama_sampler_init_greedy());
    return ch;
}
int32_t cm_sample(cm * h, llama_sampler * s) { return llama_sampler_sample(s, h->c, -1); }
void cm_sampler_free(llama_sampler * s) { llama_sampler_free(s); }

// prompt-eval / generation counters of llama.cpp (ms, tokens)
void cm_perf(cm * h, double * out4) {
    auto p = llama_perf_context(h->c);
    out4[0] = p.t_p_eval_ms; out4[1] = p.n_p_eval; out4[2] = p.t_eval_ms; out4[3] = p.n_eval;
}
}
