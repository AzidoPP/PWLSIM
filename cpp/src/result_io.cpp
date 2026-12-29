// A result as bytes (SimResult::save, SimResult::load): the compiled network, the triggers and the cache options it was recorded
// under, its pieces, samples and events.  The configurations are built again from the network at the reading.
#include "pwlsim/archive.hpp"
#include "pwlsim/result.hpp"

#include <memory>
#include <vector>

namespace pwlsim {

static constexpr int32_t RECORD_FORMAT = 2;         // raised with every change of the fields below

template <class A>
void fields(A& a, TriggerDef& t) {
    io(a, t.name, t.coef, t.cnst, t.direction, t.gate, t.value, t.delay);
}

template <class A>
void fields(A& a, KGroup& g) {
    io(a, g.name, g.x_indices, g.Lm);
}

template <class A>
void fields(A& a, CQElement& c) {
    io(a, c.name, c.x_idx, c.row, c.v, c.q);
}

template <class A>
void fields(A& a, ModeBlock& b) {
    io(a, b.name, b.kind, b.x, b.p[0], b.p[1], b.p[2], b.coef, b.cnst);
}

template <class A>
void fields(A& a, DiagElement& e) {
    io(a, e.name, e.kind, e.n1, e.n2, e.val, e.ron, e.roff, e.vf, e.swl_idx, e.br_idx, e.xf_br);
}

// what configurations and queries read; the tables of finalize_derived are derived again
template <class A>
void fields(A& a, CompiledNet& net) {
    io(a, net.version, net.nn, net.nb, net.dim, net.n, net.m, net.ic, net.N, net.nsw, net.nd, net.ncq, net.n_out);
    io(a, net.G0, net.G0_tail, net.Sx0, net.Su0, net.rowV0, net.colV);
    io(a, net.sw_rows, net.sw_tpl, net.sw_rhs, net.sw_rowV, net.sw_def, net.sw_gate, net.swl_vrow, net.swl_irow);
    io(a, net.sw_names, net.d_names, net.gate_names, net.d_tau, net.d_vf, net.d_ron, net.d_xq, net.d_ni, net.d_br);
    io(a, net.cq_els, net.seg, net.Dsel, net.Ddir, net.Ysel, net.Ydir);
    io(a, net.x_kind_code, net.x_param, net.x_cq_idx, net.x_lgroup, net.kgroups, net.w_diag, net.L_min, net.C_max);
    io(a, net.x_names, net.x_el_names, net.out_names, net.nodes);
    io(a, net.row_owner_kind, net.row_owner_name, net.col_owner_kind, net.col_owner_name, net.diag_elements);
}

bool same_network(const CompiledNet& one, const CompiledNet& other) {
    auto bytes = [](const CompiledNet& net) {
        auto& read = const_cast<CompiledNet&>(net);   // a Writer only reads what it is given
        Writer count(nullptr);
        fields(count, read);
        std::string out(count.size, '\0');
        Writer writer(out.data());
        fields(writer, read);
        return out;
    };
    return bytes(one) == bytes(other);
}

template <class A>
void fields(A& a, CacheOptions& o) {
    io(a, o.precision, o.reduce, o.h_base, o.n_osc, o.levels, o.chunk, o.cache_mb, o.alg_mb);
}

template <class A>
void fields(A& a, SampleBlock& b) {
    io(a, b.piece_idx, b.t, b.Z);
}

template <class A>
void fields(A& a, EventChange& c) {
    io(a, c.name, c.old_val, c.new_val);
}

template <class A>
void fields(A& a, EventQrr& q) {
    io(a, q.diode_name, q.Qrr, q.t_rr);
}

template <class A>
void fields(A& a, RecordedEvent& e) {
    io(a, e.t, e.kind, e.piece_idx, e.changes, e.triggered, e.v_before, e.i_before, e.v_after, e.i_after, e.didt_before,
       e.dvdt_before, e.qrr, e.t_end, e.surfaces, e.lam_min, e.lam_max, e.numeric);
}

template <class A>
void fields(A& a, SlidingFlow::Step& s) {
    io(a, s.t0, s.h, s.r[0], s.r[1], s.r[2], s.r[3], s.r[4]);
}

template <class A>
void fields(A& a, SlidingMode& m) {
    io(a, m.N, m.k, m.Ms, m.dM, m.C, m.CM0, m.CdM, m.MS, m.D, m.L, m.onto, m.scale, m.period, m.affine);
}

// what a recorder hands to its result and a reading to its own, beside the pieces
template <class A, class R>
void record_fields(A& a, R& r) {
    io(a, r.samples, r.events, r.t0, r.t1, r.z0, r.z1, r.key_start, r.final_key, r.gv0, r.viq_audit, r.has_viq_audit,
       r.near_ideal);
}

// a piece as it is written and read
struct PieceFields {
    int32_t kind = PIECE_ORDINARY;
    std::vector<ConfigKey> keys;
    double ta = 0.0, tb = 0.0;
    std::vector<double> za, zb;
    double h = 0.0;                        // of one configuration
    double duration = 0.0;                 // on tables from the exact stamps
    PairState start, end;
    SlidingMode mode;                      // of a sliding segment, whose flow starts at za
    std::vector<SlidingFlow::Step> steps;
};

template <class A>
void fields(A& a, PieceFields& p) {
    io(a, p.kind, p.keys, p.ta, p.tb, p.za, p.zb);
    if (p.kind == PIECE_SLIDING) return io(a, p.mode, p.steps);
    io(a, p.h);
    if (p.kind != PIECE_ORDINARY) io(a, p.duration, p.start, p.end);
}

static PieceFields described(const RecordedPiece& piece) {
    PieceFields p;
    p.kind = piece.kind();
    for (const auto& alg : piece.algs) p.keys.push_back(alg->key);
    p.ta = piece.ta;
    p.tb = piece.tb;
    p.za = piece.za;
    p.zb = piece.zb;
    if (const auto* sliding = dynamic_cast<const SlidingPiece*>(&piece)) {
        p.mode = sliding->mode;
        p.steps = sliding->flow.steps;
        return p;
    }
    p.h = static_cast<const OrdinaryPiece&>(piece).h;
    if (const auto* precise = dynamic_cast<const PrecisePiece*>(&piece)) {
        p.duration = precise->duration();
        p.start = precise->start;
        p.end = precise->end;
    }
    return p;
}

static std::shared_ptr<RecordedPiece> restored(PieceFields&& p, const std::shared_ptr<const CompiledNet>& net,
                                               ConfigurationCache& cache) {
    std::vector<std::shared_ptr<const Alg>> algs;
    for (const ConfigKey& key : p.keys) algs.push_back(cache.lookup(key));
    if (algs.empty() || static_cast<int32_t>(p.za.size()) != net->N || static_cast<int32_t>(p.zb.size()) != net->N)
        throw PwlException(PWL_ERR_INPUT, "a piece of the record does not belong to its network");
    if (p.kind == PIECE_SLIDING) {
        SlidingFlow flow{p.za, p.mode.affine ? p.mode.MS : Matrix(), std::move(p.steps)};
        return std::make_shared<SlidingPiece>(net, std::move(algs), std::move(p.mode), p.ta, p.tb, p.za.data(), p.zb.data(),
                                              std::move(flow));
    }
    if (p.kind == PIECE_ORDINARY)
        return std::make_shared<OrdinaryPiece>(net, algs[0], p.ta, p.tb, p.za.data(), p.zb.data(), p.h);
    const auto tables = cache.dynamics(algs[0]);
    if (!tables->exact.generator)
        throw PwlException(PWL_ERR_INPUT, "a configuration of the record is on tables from the exact stamps, and here it is not");
    auto piece = std::make_shared<PrecisePiece>(net, tables->stepped, p.ta, p.tb, p.za.data(), p.zb.data(), p.h, *tables, p.duration,
                                                std::move(p.start), p.end);
    piece->dyn_weak = tables;
    return piece;
}

size_t SimResult::save(char* out) const {
    Writer a(out);
    int32_t format = RECORD_FORMAT;
    auto& self = const_cast<SimResult&>(*this);       // a Writer only reads what it is given
    auto triggers = cache->triggers();
    auto options = cache->options();
    io(a, format, const_cast<CompiledNet&>(*net), triggers, options, self.T, self.extras);
    record_fields(a, self);
    int64_t count = static_cast<int64_t>(pieces.size());
    field(a, count);
    for (const auto& piece : pieces) {
        PieceFields p = described(*piece);
        field(a, p);
    }
    return a.size;
}

std::shared_ptr<SimResult> SimResult::load(const char* from, size_t size) {
    Reader a(from, size);
    int32_t format = 0;
    field(a, format);
    if (format != RECORD_FORMAT)
        throw PwlException(PWL_ERR_INPUT, "a record of format " + std::to_string(format) + ", not " + std::to_string(RECORD_FORMAT));
    auto net = std::make_shared<CompiledNet>();
    std::vector<TriggerDef> triggers;
    CacheOptions options;
    double period = 0.0;
    int32_t extras = EXTRAS_FULL;
    io(a, *net, triggers, options, period, extras);
    net->finalize_derived();
    auto cache = std::make_shared<ConfigurationCache>(net, std::move(triggers), options);
    Recorder record(cache, {});
    record_fields(a, record);
    int64_t count = 0;
    field(a, count);
    for (int64_t i = 0; i < count; ++i) {
        PieceFields p;
        field(a, p);
        record.pieces.push_back(restored(std::move(p), net, *cache));
    }
    auto result = std::make_shared<SimResult>(std::move(record), period);
    result->extras = extras;
    return result;
}

} // namespace pwlsim
