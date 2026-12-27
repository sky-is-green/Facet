#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml-backend.h"
#include <nlohmann/json.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>

using json = nlohmann::json;

static const int NL = 40;
static const int HID = 2048;
static const int NEXP = 256;
static const int TOPK = 12;

struct ProbeState {
    std::vector<std::vector<float>> rarity_w, rarity_m, energy_w, energy_m;
    std::vector<double> sum_ent, sum_maxp, sum_top12, sum_rar_w, sum_rar_m, sum_ene_w, sum_ene_m;
    std::vector<double> last_ent, last_maxp, last_top12, last_rar_w, last_rar_m, last_ene_w, last_ene_m;
    std::vector<double> sum_cnt, last_cnt;
    std::vector<float> hidden_last; // (NL+1)*HID
    std::vector<std::vector<int32_t>> topk_cur;
    bool have_hidden = false;
    bool collect = false;
    bool final_chunk = false;
    std::vector<uint8_t> tmp;
    int hidden_layer_norm = NL;

    void reset_item() {
        for (auto * v : {&sum_ent,&sum_maxp,&sum_top12,&sum_rar_w,&sum_rar_m,&sum_ene_w,&sum_ene_m,
                         &last_ent,&last_maxp,&last_top12,&last_rar_w,&last_rar_m,&last_ene_w,&last_ene_m,&sum_cnt,&last_cnt}) {
            v->assign(NL, 0.0);
        }
        hidden_last.assign((NL + 1) * HID, 0.0f);
        if ((int)topk_cur.size() != NL) topk_cur.assign(NL, {});
        have_hidden = false;
        final_chunk = false;
    }
};

static int parse_layer(const char * name, const char * prefix) {
    size_t n = strlen(prefix);
    if (strncmp(name, prefix, n) != 0) return -1;
    const char * p = name + n;
    if (*p == '\0') return -1;
    int v = 0;
    while (*p) {
        if (*p < '0' || *p > '9') return -1;
        v = v * 10 + (*p - '0');
        p++;
    }
    return v;
}

static bool wanted_name(const char * name) {
    if (strcmp(name, "result_norm") == 0) return true;
    if (parse_layer(name, "ffn_out-") >= 0) return true;
    if (parse_layer(name, "ffn_moe_probs-") >= 0) return true;
    if (parse_layer(name, "ffn_moe_topk-") >= 0) return true;
    if (parse_layer(name, "ffn_moe_weights_norm-") >= 0) return true;
    return false;
}

static bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    auto * p = (ProbeState *) ud;
    if (ask) return wanted_name(t->name);
    if (!p->collect) return true;

    int l = parse_layer(t->name, "ffn_out-");
    if (l >= 0 && l < NL) {
        if (p->final_chunk && t->ne[0] == HID) {
            int64_t ntok = t->ne[1];
            if (ntok < 1) return true;
            std::vector<float> col(HID);
            size_t off = (size_t)(ntok - 1) * (size_t)t->nb[1];
            ggml_backend_tensor_get(t, col.data(), off, HID * sizeof(float));
            memcpy(&p->hidden_last[l * HID], col.data(), HID * sizeof(float));
            p->have_hidden = true;
        }
        return true;
    }
    if (strcmp(t->name, "result_norm") == 0) {
        if (p->final_chunk && t->ne[0] == HID) {
            int64_t ntok = t->ne[1];
            std::vector<float> col(HID);
            size_t off = (size_t)(ntok - 1) * (size_t)t->nb[1];
            ggml_backend_tensor_get(t, col.data(), off, HID * sizeof(float));
            memcpy(&p->hidden_last[NL * HID], col.data(), HID * sizeof(float));
            p->have_hidden = true;
        }
        return true;
    }

    int lp = parse_layer(t->name, "ffn_moe_probs-");
    int lt = parse_layer(t->name, "ffn_moe_topk-");
    int lw = parse_layer(t->name, "ffn_moe_weights_norm-");
    if (lp >= 0 && lp < NL) {
        int64_t ntok = t->ne[1];
        if (t->ne[0] != NEXP) return true;
        size_t nbytes = (size_t)NEXP * ntok * sizeof(float);
        p->tmp.resize(nbytes);
        ggml_backend_tensor_get(t, p->tmp.data(), 0, nbytes);
        const float * probs = (const float *) p->tmp.data();
        double &se = p->sum_ent[lp], &sm = p->sum_maxp[lp], &st = p->sum_top12[lp];
        double ent_sum = 0, max_sum = 0, top12_sum = 0;
        double lent = 0, lmax = 0, ltop12 = 0;
        for (int64_t ti = 0; ti < ntok; ti++) {
            const float * row = probs + (size_t)ti * NEXP;
            double ent = 0, mx = 0;
            float tmp[NEXP];
            for (int e = 0; e < NEXP; e++) {
                float q = row[e] > 1e-12f ? row[e] : 1e-12f;
                ent -= q * log(q);
                if (row[e] > mx) mx = row[e];
                tmp[e] = row[e];
            }
            std::partial_sort(tmp, tmp + TOPK, tmp + NEXP, std::greater<float>());
            double t12 = 0; for (int e = 0; e < TOPK; e++) t12 += tmp[e];
            ent_sum += ent; max_sum += mx; top12_sum += t12;
            if (p->final_chunk && ti == ntok - 1) { lent = ent; lmax = mx; ltop12 = t12; }
        }
        se += ent_sum; sm += max_sum; st += top12_sum;
        p->sum_cnt[lp] += (double) ntok;
        if (p->final_chunk) { p->last_ent[lp] = lent; p->last_maxp[lp] = lmax; p->last_top12[lp] = ltop12; p->last_cnt[lp] = 1; }
        return true;
    }
    if (lt >= 0 && lt < NL) {
        int64_t ntok = t->ne[1];
        if (t->ne[0] != TOPK) return true;
        size_t nbytes = (size_t)TOPK * ntok * sizeof(int32_t);
        p->tmp.resize(nbytes);
        ggml_backend_tensor_get(t, p->tmp.data(), 0, nbytes);
        const int32_t * ids = (const int32_t *) p->tmp.data();
        p->topk_cur[lt].assign(ids, ids + TOPK * ntok);
        return true;
    }
    if (lw >= 0 && lw < NL) {
        // tensor may have shape [12,ntok] or [1,12,ntok]? handle ne0==1 vs ne0==12
        int64_t ntok = t->ne[1];
        if (t->ne[0] == 1 && t->ne[2] == TOPK) {
            // unlikely layout
            return true;
        }
        if (t->ne[0] != TOPK) return true;
        size_t nbytes = (size_t)TOPK * ntok * sizeof(float);
        p->tmp.resize(nbytes);
        ggml_backend_tensor_get(t, p->tmp.data(), 0, nbytes);
        const float * w = (const float *) p->tmp.data();
        if ((int)p->topk_cur[lw].size() != TOPK * ntok) return true;
        double srw=0, srm=0, sew=0, sem=0, lrw=0, lrm=0, lew=0, lem=0;
        for (int64_t ti = 0; ti < ntok; ti++) {
            const int32_t * idrow = &p->topk_cur[lw][ti * TOPK];
            const float * wrow = w + (size_t)ti * TOPK;
            double rw=0, rm=0, ew=0, em=0, wsum=0;
            for (int k = 0; k < TOPK; k++) {
                int e = idrow[k];
                if (e < 0 || e >= NEXP) continue;
                double ww = wrow[k];
                wsum += ww;
                rw += ww * p->rarity_w[lw][e];
                rm += ww * p->rarity_m[lw][e];
                ew += ww * p->energy_w[lw][e];
                em += ww * p->energy_m[lw][e];
            }
            if (wsum > 0) { rw/=wsum; rm/=wsum; ew/=wsum; em/=wsum; }
            srw += rw; srm += rm; sew += ew; sem += em;
            if (p->final_chunk && ti == ntok - 1) { lrw=rw; lrm=rm; lew=ew; lem=em; }
        }
        p->sum_rar_w[lw] += srw; p->sum_rar_m[lw] += srm; p->sum_ene_w[lw] += sew; p->sum_ene_m[lw] += sem;
        if (p->final_chunk) { p->last_rar_w[lw]=lrw; p->last_rar_m[lw]=lrm; p->last_ene_w[lw]=lew; p->last_ene_m[lw]=lem; }
        return true;
    }
    return true;
}

int main(int argc, char ** argv) {
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    params.warmup = false;
    const char * tokfile = getenv("PROBE_TOKENS");
    const char * featout = getenv("PROBE_OUT");
    const char * hidout = getenv("PROBE_HIDDEN");
    const char * calout = getenv("PROBE_CALIB");
    const char * statsfile = getenv("PROBE_STATS");
    if (!tokfile || !featout || !hidout || !calout || !statsfile) {
        fprintf(stderr, "set PROBE_TOKENS PROBE_OUT PROBE_HIDDEN PROBE_CALIB PROBE_STATS\n"); return 2;
    }
    ProbeState ps;
    // load imatrix stats
    {
        std::ifstream f(statsfile);
        json j; f >> j;
        auto load = [&](const char * key, const char * field, std::vector<std::vector<float>> & dst, bool rarity) {
            dst.assign(NL, std::vector<float>(NEXP, 0.0f));
            double gmean = 0; int gn = 0;
            for (int l = 0; l < NL; l++) {
                const auto & arr = j[key][field][l];
                std::vector<float> vals(NEXP);
                double s = 0; int n = 0;
                for (int e = 0; e < NEXP; e++) {
                    float v = arr[e];
                    vals[e] = v;
                    if (std::isfinite(v)) { s += v; n++; }
                }
                double mean = n ? s / n : 0.0;
                for (int e = 0; e < NEXP; e++) {
                    float v = vals[e];
                    if (!std::isfinite(v) || v < 0) v = (float) mean;
                    if (rarity) dst[l][e] = (float)(-log((v + 1.0) / (1.0 + mean * NEXP)));
                    else dst[l][e] = v;
                }
            }
        };
        load("wiki", "counts", ps.rarity_w, true);
        load("mixed", "counts", ps.rarity_m, true);
        load("wiki", "energy", ps.energy_w, false);
        load("mixed", "energy", ps.energy_m, false);
    }
    ps.hidden_layer_norm = NL;
    params.cb_eval = cb_eval;
    params.cb_eval_user_data = &ps;
    llama_backend_init();
    auto init = common_init_from_params(params);
    auto * ctx = init->context();
    auto * model = llama_get_model(ctx);
    if (!ctx || !model) { fprintf(stderr, "model init failed\n"); return 3; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    int n_vocab = llama_vocab_n_tokens(vocab);
    const int batch_max = 512;
    llama_batch batch = llama_batch_init(batch_max, 0, 1);
    std::ifstream fin(tokfile);
    std::ofstream fout(featout);
    std::ofstream fhid(hidout, std::ios::binary);
    std::ofstream fcal(calout, std::ios::binary);
    int64_t item_idx = 0, cal_idx = 0;
    std::string line;
    int n_processed = 0;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        json row = json::parse(line);
        std::string id = row["id"];
        std::string kind = row["kind"];
        std::vector<llama_token> toks = row["tokens"].get<std::vector<llama_token>>();
        int n = (int) toks.size();
        if (n < 1) continue;
        ps.reset_item();
        ps.collect = true;
        llama_memory_clear(llama_get_memory(ctx), true);
        int rc = 0;
        for (int start = 0; start < n; start += batch_max) {
            int cnt = std::min(batch_max, n - start);
            bool final_chunk = (start + cnt >= n);
            ps.final_chunk = final_chunk;
            batch.n_tokens = cnt;
            for (int i = 0; i < cnt; i++) {
                batch.token[i] = toks[start + i];
                batch.pos[i] = start + i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = (final_chunk && i == cnt - 1) ? 1 : 0;
            }
            rc = llama_decode(ctx, batch);
            if (rc != 0) { fprintf(stderr, "decode fail rc=%d id=%s\n", rc, id.c_str()); break; }
        }
        ps.collect = false;
        if (rc != 0) continue;
        // logits stats
        float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) { fprintf(stderr, "no logits for %s\n", id.c_str()); continue; }
        float mx = -1e30f, mx2 = -1e30f; int imx = 0;
        for (int i = 0; i < n_vocab; i++) {
            float v = logits[i];
            if (v > mx) { mx2 = mx; mx = v; imx = i; }
            else if (v > mx2) mx2 = v;
        }
        double sumexp = 0;
        for (int i = 0; i < n_vocab; i++) sumexp += exp((double)logits[i] - mx);
        double logZ = (double)mx + log(sumexp);
        double sumpx = 0;
        for (int i = 0; i < n_vocab; i++) {
            double p = exp((double)logits[i] - logZ);
            sumpx += p * logits[i];
        }
        double ent = logZ - sumpx;
        double maxp = 1.0 / sumexp;
        double margin = (double)mx - (double)mx2;
        // aggregate router stats
        auto mean_layers = [&](const std::vector<double> & v, const std::vector<double> & cnt) {
            double s = 0, c = 0;
            for (int l = 0; l < NL; l++) { if (cnt[l] > 0) { s += v[l] / cnt[l]; c += 1; } }
            return c > 0 ? s / c : 0.0;
        };
        auto mean_layers_direct = [&](const std::vector<double> & v) {
            double s = 0; int c = 0;
            for (int l = 0; l < NL; l++) { s += v[l]; c++; }
            return c ? s / c : 0.0;
        };
        json o;
        o["id"] = id; o["kind"] = kind; o["n_tokens"] = n;
        if (row.contains("domain")) o["domain"] = row["domain"];
        o["next_entropy"] = ent;
        o["next_max_prob"] = maxp;
        o["next_margin"] = margin;
        o["next_top1_token"] = imx;
        o["router_entropy_mean"] = mean_layers(ps.sum_ent, ps.sum_cnt);
        o["router_max_prob_mean"] = mean_layers(ps.sum_maxp, ps.sum_cnt);
        o["router_top12_mass_mean"] = mean_layers(ps.sum_top12, ps.sum_cnt);
        o["router_entropy_last"] = mean_layers(ps.last_ent, ps.last_cnt);
        o["router_max_prob_last"] = mean_layers(ps.last_maxp, ps.last_cnt);
        o["router_top12_mass_last"] = mean_layers(ps.last_top12, ps.last_cnt);
        o["rarity_wiki_mean"] = mean_layers(ps.sum_rar_w, ps.sum_cnt);
        o["rarity_mixed_mean"] = mean_layers(ps.sum_rar_m, ps.sum_cnt);
        o["energy_wiki_mean"] = mean_layers(ps.sum_ene_w, ps.sum_cnt);
        o["energy_mixed_mean"] = mean_layers(ps.sum_ene_m, ps.sum_cnt);
        o["rarity_wiki_last"] = mean_layers_direct(ps.last_rar_w);
        o["rarity_mixed_last"] = mean_layers_direct(ps.last_rar_m);
        o["energy_wiki_last"] = mean_layers_direct(ps.last_ene_w);
        o["energy_mixed_last"] = mean_layers_direct(ps.last_ene_m);
        if (kind == "calib") {
            o["hidden_idx"] = cal_idx;
            fcal.write((const char *) ps.hidden_last.data(), ps.hidden_last.size() * sizeof(float));
            cal_idx++;
        } else {
            o["hidden_idx"] = item_idx;
            fhid.write((const char *) ps.hidden_last.data(), ps.hidden_last.size() * sizeof(float));
            item_idx++;
        }
        fout << o.dump() << "\n";
        fout.flush();
        n_processed++;
        if (n_processed % 50 == 0) fprintf(stderr, "processed %d items\n", n_processed);
    }
    fout.close(); fhid.close(); fcal.close();
    fprintf(stderr, "DONE processed=%d items=%lld calib=%lld hidden_dim=%d\n", n_processed, (long long)item_idx, (long long)cal_idx, (NL+1)*HID);
    llama_batch_free(batch);
    llama_backend_free();
    return 0;
}
