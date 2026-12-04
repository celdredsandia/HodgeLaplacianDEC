#include "hodge/coefficient.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <sstream>

#include <declib/io/checkpoint.hpp>

#include "hodge/form_basis.hpp"
#include "hodge/problem_spec.hpp"

namespace hodge {

// ---------------------------------------------------------------- jets

Jet operator*(const Jet& a, const Jet& b) noexcept
{
    Jet r;
    r.v = a.v * b.v;
    for (int i = 0; i < 3; ++i) {
        r.g[i] = a.g[i] * b.v + a.v * b.g[i];
        for (int j = 0; j < 3; ++j)
            r.H[i][j] = a.H[i][j] * b.v + a.g[i] * b.g[j] + a.g[j] * b.g[i] + a.v * b.H[i][j];
    }
    return r;
}

Jet reciprocal(const Jet& a) noexcept
{
    // f = 1/a: f_i = -a_i / a^2, f_ij = 2 a_i a_j / a^3 - a_ij / a^2.
    Jet r;
    const Real a2 = a.v * a.v;
    r.v = 1 / a.v;
    for (int i = 0; i < 3; ++i) {
        r.g[i] = -a.g[i] / a2;
        for (int j = 0; j < 3; ++j) r.H[i][j] = 2 * a.g[i] * a.g[j] / (a2 * a.v) - a.H[i][j] / a2;
    }
    return r;
}

namespace {

Jet trig_jet(const TrigTerm& t, int n, const Real* x)
{
    Jet j;
    j.v = t(n, x);
    for (int b = 0; b < n; ++b) {
        const TrigTerm tb = t.derivative(b);
        j.g[b] = tb(n, x);
        for (int c = 0; c < n; ++c) j.H[b][c] = tb.derivative(c)(n, x);
    }
    return j;
}

void add(Jet& a, const Jet& b, Real s = 1)
{
    a.v += s * b.v;
    for (int i = 0; i < 3; ++i) {
        a.g[i] += s * b.g[i];
        for (int j = 0; j < 3; ++j) a.H[i][j] += s * b.H[i][j];
    }
}

std::vector<Real> numbers(const std::string& s, char sep = ',')
{
    std::vector<Real> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, sep)) {
        if (item.empty()) continue;
        try {
            std::size_t pos = 0;
            out.push_back(std::stod(item, &pos));
            if (pos != item.size()) throw std::invalid_argument(item);
        } catch (const std::exception&) {
            throw SpecError("bad number '" + item + "' in a coefficient");
        }
    }
    return out;
}

std::vector<std::string> split(const std::string& s, char sep)
{
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, sep)) out.push_back(item);
    return out;
}

std::string join(const std::vector<Real>& v)
{
    std::ostringstream s;
    s.precision(17);
    bool first = true;
    for (Real x : v) {
        if (std::isnan(x)) continue; // unset box axes
        s << (first ? "" : ",") << x;
        first = false;
    }
    return s.str();
}

} // namespace

// ---------------------------------------------------------------- CoefficientSpec

Real CoefficientSpec::value_at(int n, const Real* x) const
{
    switch (type) {
    case Type::Constant: return value;
    case Type::Trig: {
        Real v = mean;
        for (const auto& t : terms) v += t(n, x);
        return v;
    }
    case Type::Layers: {
        std::size_t i = 0;
        while (i < interfaces.size() && x[axis] > interfaces[i]) ++i;
        return values.at(i);
    }
    case Type::Box: {
        for (int a = 0; a < n; ++a)
            if (x[a] < lo[a] || x[a] > hi[a]) return outside;
        return inside;
    }
    case Type::Checkpoint: break;
    }
    throw SpecError("a checkpoint coefficient has no point values here (read it through declib::Material)");
}

Jet CoefficientSpec::jet(int n, const Real* x) const
{
    if (type == Type::Trig) {
        Jet j = Jet::constant(mean);
        for (const auto& t : terms) add(j, trig_jet(t, n, x));
        return j;
    }
    return Jet::constant(value_at(n, x));
}

void CoefficientSpec::validate(int n) const
{
    auto fail = [](const std::string& m) { throw SpecError("coefficient: " + m); };
    switch (type) {
    case Type::Constant:
        if (!(value > 0)) fail("a constant must be positive");
        break;
    case Type::Trig: {
        Real amp = 0;
        for (const auto& t : terms) amp += std::abs(t.amplitude);
        if (!(mean > amp)) fail("a trig coefficient needs mean > sum of |amplitudes| to stay positive");
        break;
    }
    case Type::Layers:
        if (axis < 0 || axis >= n) fail("layers axis out of range");
        if (values.size() != interfaces.size() + 1) fail("layers need one more value than interfaces");
        if (!std::is_sorted(interfaces.begin(), interfaces.end())) fail("layer interfaces must increase");
        for (Real v : values)
            if (!(v > 0)) fail("layer values must be positive");
        break;
    case Type::Box:
        if (!(inside > 0) || !(outside > 0)) fail("box values must be positive");
        for (int a = 0; a < n; ++a)
            if (!(hi[a] > lo[a])) fail("a box needs hi > lo on every axis");
        break;
    case Type::Checkpoint:
        if (file.empty() || dataset.empty()) fail("a checkpoint coefficient needs a file and a dataset");
        break;
    }
}

std::string CoefficientSpec::to_string() const
{
    std::ostringstream s;
    s.precision(17);
    switch (type) {
    case Type::Constant: s << "constant:" << value; break;
    case Type::Trig:
        s << "trig:" << mean << ":";
        for (std::size_t i = 0; i < terms.size(); ++i) {
            const auto& t = terms[i];
            s << (i ? ";" : "") << t.amplitude;
            for (Real w : t.omega) s << "," << w;
            for (Real p : t.phase) s << "," << p;
        }
        break;
    case Type::Layers: s << "layers:" << axis << ":" << join(interfaces) << ":" << join(values); break;
    case Type::Box:
        s << "box:" << join({lo[0], lo[1], lo[2]}) << ":" << join({hi[0], hi[1], hi[2]}) << ":" << inside << ":"
          << outside;
        break;
    case Type::Checkpoint: s << "checkpoint:" << file << ":" << dataset; break;
    }
    return s.str();
}

CoefficientSpec CoefficientSpec::parse(const std::string& text)
{
    const auto parts = split(text, ':');
    if (parts.empty()) throw SpecError("empty coefficient");
    CoefficientSpec c;
    const std::string& kind = parts[0];
    auto need = [&](std::size_t n) {
        if (parts.size() != n) throw SpecError("coefficient '" + text + "': expected " + std::to_string(n - 1) +
                                               " fields after '" + kind + "'");
    };
    auto one = [&](const std::string& s) {
        const auto v = numbers(s);
        if (v.size() != 1) throw SpecError("coefficient '" + text + "': expected one number in '" + s + "'");
        return v[0];
    };
    if (kind == "constant") {
        need(2);
        c.type = Type::Constant;
        c.value = one(parts[1]);
    } else if (kind == "trig") {
        if (parts.size() != 2 && parts.size() != 3) need(3);
        c.type = Type::Trig;
        c.mean = one(parts[1]);
        if (parts.size() == 3)
            for (const auto& term : split(parts[2], ';')) {
                if (term.empty()) continue;
                const auto v = numbers(term);
                if (v.size() != 7) throw SpecError("trig term '" + term + "': expected A,wx,wy,wz,px,py,pz");
                TrigTerm t;
                t.amplitude = v[0];
                for (int a = 0; a < 3; ++a) {
                    t.omega[a] = v[1 + a];
                    t.phase[a] = v[4 + a];
                }
                c.terms.push_back(t);
            }
    } else if (kind == "layers") {
        need(4);
        c.type = Type::Layers;
        const std::string& ax = parts[1];
        if (ax == "x") c.axis = 0;
        else if (ax == "y") c.axis = 1;
        else if (ax == "z") c.axis = 2;
        else c.axis = static_cast<int>(one(ax));
        c.interfaces = numbers(parts[2]);
        c.values = numbers(parts[3]);
    } else if (kind == "box") {
        need(5);
        c.type = Type::Box;
        const auto lo = numbers(parts[1]), hi = numbers(parts[2]);
        if (lo.size() > 3 || hi.size() > 3 || lo.size() != hi.size()) throw SpecError("box: bad corners in '" + text + "'");
        for (std::size_t a = 0; a < lo.size(); ++a) {
            c.lo[a] = lo[a];
            c.hi[a] = hi[a];
        }
        // Axes without corners stay NaN, so validate() rejects the box in higher dimensions.
        for (std::size_t a = lo.size(); a < 3; ++a) c.lo[a] = c.hi[a] = std::numeric_limits<Real>::quiet_NaN();
        c.inside = one(parts[3]);
        c.outside = one(parts[4]);
    } else if (kind == "checkpoint") {
        if (parts.size() < 3) need(3);
        c.type = Type::Checkpoint;
        c.dataset = parts.back();
        // The file name may contain ':' (rare); join the middle parts.
        for (std::size_t i = 1; i + 1 < parts.size(); ++i) c.file += (i > 1 ? ":" : "") + parts[i];
    } else {
        throw SpecError("unknown coefficient type '" + kind + "' (constant, trig, layers, box or checkpoint)");
    }
    return c;
}

// ---------------------------------------------------------------- physics

std::string to_string(Physics p)
{
    switch (p) {
    case Physics::None: return "none";
    case Physics::Diffusion: return "diffusion";
    case Physics::Electromagnetics: return "electromagnetics";
    }
    return "?";
}

Physics parse_physics(const std::string& s)
{
    if (s == "none") return Physics::None;
    if (s == "diffusion") return Physics::Diffusion;
    if (s == "electromagnetics") return Physics::Electromagnetics;
    throw SpecError("unknown physics '" + s + "' (diffusion or electromagnetics)");
}

bool CoefficientsSpec::smooth() const noexcept
{
    for (const auto& [name, c] : by_name)
        for (const auto& s : c)
            if (!s.is_smooth()) return false;
    return true;
}

bool CoefficientsSpec::scalar_constant() const noexcept
{
    for (const auto& [name, c] : by_name)
        if (c.size() != 1 || c[0].type != CoefficientSpec::Type::Constant) return false;
    return true;
}

std::string CoefficientsSpec::summary() const
{
    std::ostringstream s;
    s << to_string(physics);
    for (const auto& [name, c] : by_name) {
        s << " " << name << "=";
        for (std::size_t i = 0; i < c.size(); ++i) s << (i ? "|" : "") << c[i].to_string();
    }
    s << " average=" << declib::to_string(average);
    return s.str();
}

SlotTable physical_slots(Physics physics, int n, int ks)
{
    using FK = declib::FieldKind;
    // A tensor reading only where the slot degree is 1 or n-1 (in n >= 2).
    auto rd = [n](int d, FK kind) -> std::optional<FK> {
        if (n >= 2 && (d == 1 || d == n - 1)) return kind;
        if (n == 1) return kind; // one component: a scalar either way
        return std::nullopt;
    };
    SlotTable t;
    if (physics == Physics::Diffusion) {
        if (ks == 0) {
            t.mass = Slot{"density", 1, std::nullopt};
            t.upper = Slot{"conductivity", 1, rd(1, FK::OneForm)}; // gradient
        } else if (ks == n) {
            t.lower = Slot{"conductivity", -1, rd(n - 1, FK::NMinusOneForm)}; // flux
            t.mass = Slot{"density", -1, std::nullopt};
        } else if (ks == n - 1) {
            t.lower = Slot{"gauge", 1, std::nullopt};
            t.mass = Slot{"conductivity", -1, rd(n - 1, FK::NMinusOneForm)}; // flux
            t.upper = Slot{"density", -1, std::nullopt};
        } else {
            throw SpecError("diffusion has no proxy for straight " + std::to_string(ks) + "-forms in " +
                            std::to_string(n) + "D; use electromagnetics");
        }
    } else if (physics == Physics::Electromagnetics) {
        if (ks == 1) {
            t.lower = Slot{"gauge", 1, std::nullopt};
            t.mass = Slot{"permittivity", 1, rd(1, FK::OneForm)}; // E
            if (n >= 2) t.upper = Slot{"permeability", -1, n == 3 ? rd(2, FK::NMinusOneForm) : std::nullopt}; // B
        } else if (ks == 2 && n == 3) {
            t.lower = Slot{"gauge", 1, std::nullopt};
            t.mass = Slot{"permeability", -1, rd(2, FK::NMinusOneForm)}; // B
        } else if (ks == 0) {
            t.upper = Slot{"permittivity", 1, rd(1, FK::OneForm)}; // E = -grad phi
        } else if (ks == n) {
            t.lower = Slot{"permittivity", -1, rd(n - 1, FK::NMinusOneForm)}; // D
        }
    }
    return t;
}

std::vector<std::string> allowed_names(Physics physics, int n, int k, Orientation o)
{
    const int ks = o == Orientation::Straight ? k : n - k;
    const SlotTable t = physical_slots(physics, n, ks);
    std::vector<std::string> out;
    for (const auto* s : {&t.lower, &t.mass, &t.upper})
        if (*s) out.push_back((*s)->name);
    return out;
}

bool tensor_name(const std::string& name) noexcept
{
    return name == "conductivity" || name == "permittivity" || name == "permeability";
}

// ---------------------------------------------------------------- Weights

Weights Weights::build(const ProblemSpec& spec, const declib::FormType& solved)
{
    Weights W;
    const CoefficientsSpec& cs = spec.coefficients;
    if (cs.empty()) return W;
    const int n = spec.dimension;
    W.n_ = n;
    W.average_ = cs.average;
    const int ks = spec.orientation == Orientation::Straight ? spec.degree : n - spec.degree;
    const SlotTable t = physical_slots(cs.physics, n, ks);
    // Straight slots by straight degree.
    std::map<int, Slot> slots;
    if (t.lower) slots[ks - 1] = *t.lower;
    if (t.mass) slots[ks] = *t.mass;
    if (t.upper) slots[ks + 1] = *t.upper;
    for (const auto& [name, c] : cs.by_name) {
        bool found = false;
        for (const auto& [d, s] : slots)
            if (s.name == name) {
                found = true;
                const bool tensor = c.size() > 1;
                if (tensor && (!tensor_name(name) || !s.reading))
                    throw SpecError("coefficient '" + name + "' must be a scalar here (it weights " +
                                    std::to_string(d) + "-forms in " + std::to_string(n) + "D)");
                if (tensor && static_cast<int>(c.size()) != n)
                    throw SpecError("a diagonal tensor '" + name + "' needs " + std::to_string(n) + " entries");
            }
        if (!found) {
            std::string allowed;
            for (const auto& [d, s] : slots) allowed += (allowed.empty() ? "" : ", ") + s.name;
            throw SpecError("coefficient '" + name + "' does not enter this " + to_string(cs.physics) + " problem" +
                            (allowed.empty() ? std::string(" (no coefficients do)") : " (allowed: " + allowed + ")"));
        }
    }
    const bool straight = solved.orientation == Orientation::Straight;
    for (int d = solved.degree - 1; d <= solved.degree + 1; ++d) {
        if (d < 0 || d > n) continue;
        const int sd = straight ? d : n - d;
        const auto it = slots.find(sd);
        if (it == slots.end()) continue;
        const auto c = cs.by_name.find(it->second.name);
        if (c == cs.by_name.end()) continue;
        Entry e;
        e.coef = c->second;
        e.power = straight ? it->second.power : -it->second.power;
        e.straight_power = it->second.power;
        e.complement = !straight;
        e.reading = it->second.reading.value_or(declib::FieldKind::OneForm);
        e.name = it->second.name;
        W.entries_[static_cast<std::size_t>(d)] = std::move(e);
        W.active_ = true;
    }
    return W;
}

bool Weights::has(int j) const noexcept { return j >= 0 && j < 4 && entries_[static_cast<std::size_t>(j)].has_value(); }

const std::string& Weights::name(int j) const noexcept
{
    static const std::string none;
    return has(j) ? entries_[static_cast<std::size_t>(j)]->name : none;
}

bool Weights::constant(int j) const noexcept
{
    if (!has(j)) return true;
    for (const auto& s : entries_[static_cast<std::size_t>(j)]->coef)
        if (s.type != CoefficientSpec::Type::Constant) return false;
    return true;
}

bool Weights::scalar_constant() const noexcept
{
    for (const auto& e : entries_)
        if (e && (e->coef.size() != 1 || e->coef[0].type != CoefficientSpec::Type::Constant)) return false;
    return true;
}

bool Weights::smooth() const noexcept
{
    for (const auto& e : entries_)
        if (e)
            for (const auto& s : e->coef)
                if (!s.is_smooth()) return false;
    return true;
}

Real Weights::constant_value(int j) const
{
    if (!has(j)) return 1;
    const Entry& e = *entries_[static_cast<std::size_t>(j)];
    if (e.coef.size() != 1 || e.coef[0].type != CoefficientSpec::Type::Constant)
        throw std::logic_error("Weights::constant_value: not a scalar constant");
    return e.power > 0 ? e.coef[0].value : 1 / e.coef[0].value;
}

Jet Weights::factor(int j, unsigned mask, const Real* x) const
{
    if (!has(j)) return Jet::constant(1);
    const Entry& e = *entries_[static_cast<std::size_t>(j)];
    const unsigned all = (1u << n_) - 1u;
    const unsigned A = e.complement ? (all & ~mask) : mask;
    std::size_t comp = 0;
    if (e.coef.size() > 1) {
        const unsigned m = e.reading == declib::FieldKind::OneForm ? A : (all & ~A);
        if (std::popcount(m) != 1) throw std::logic_error("Weights::factor: tensor on a component with no axis");
        comp = static_cast<std::size_t>(std::countr_zero(m));
    }
    const Jet c = e.coef[comp].jet(n_, x);
    return e.power > 0 ? c : reciprocal(c);
}

declib::MaterialSet Weights::materials(const declib::DiscreteManifold& M) const
{
    declib::MaterialSet out;
    if (!active_) return out;
    const auto& G = M.geometry_ptr();
    for (int j = 0; j < 4; ++j) {
        if (!has(j)) continue;
        const Entry& e = *entries_[static_cast<std::size_t>(j)];
        declib::Material::Options opt;
        opt.average = average_;
        opt.reading = e.reading;
        // A coefficient that enters through its reciprocal maps the twisted
        // intensity to the straight flux: layered averages in series along
        // the twisted member.
        opt.series = e.straight_power > 0 ? declib::MaterialSeries::Straight : declib::MaterialSeries::Twisted;
        declib::MaterialPtr m;
        const int nc = static_cast<int>(e.coef.size());
        bool all_constant = true, any_trig = false, any_cells = false;
        for (const auto& s : e.coef) {
            all_constant = all_constant && s.type == CoefficientSpec::Type::Constant;
            any_trig = any_trig || s.type == CoefficientSpec::Type::Trig;
            any_cells = any_cells || s.is_piecewise_constant();
        }
        if (e.coef.front().type == CoefficientSpec::Type::Checkpoint) {
            if (nc != 1) throw SpecError("a checkpoint coefficient is one dataset (with n components for a tensor)");
            auto file = declib::CheckpointFile::open(M.topology().comm(), e.coef[0].file, declib::FileMode::Read);
            m = declib::Material::from_checkpoint(G, *file, e.coef[0].dataset, opt);
            file->close();
        } else if (all_constant && nc == 1) {
            m = declib::Material::constant(G, e.coef[0].value);
        } else {
            const int n = n_;
            const PhysicalCoefficient coef = e.coef;
            auto f = [coef, n](std::span<const Real> x, std::span<Real> v) {
                for (std::size_t c = 0; c < coef.size(); ++c) v[c] = coef[c].value_at(n, x.data());
            };
            m = (any_cells && !any_trig) ? declib::Material::from_cells(G, f, nc, opt)
                                         : declib::Material::from_function(G, f, nc, opt);
        }
        out.set(j, e.power > 0 ? m : m->reciprocal());
    }
    return out;
}

// ---------------------------------------------------------------- WeightedExact

namespace {

// Per-component jets of a form of degree k.
struct FormJet {
    int n = 0;
    int k = 0;
    std::vector<Jet> c;
};

FormJet jet_of(const ManufacturedForm& u, const Real* x)
{
    FormJet f{u.dimension(), u.degree(), std::vector<Jet>(static_cast<std::size_t>(binomial(u.dimension(), u.degree())))};
    for (std::size_t i = 0; i < f.c.size(); ++i)
        for (const auto& t : u.terms(static_cast<int>(i))) add(f.c[i], trig_jet(t, f.n, x));
    return f;
}

// Multiply each component by the weight factor of degree f.k (or divide).
FormJet scale(const Weights& W, const FormJet& f, const Real* x, bool divide)
{
    FormJet r = f;
    const auto masks = basis_masks(f.n, f.k);
    for (std::size_t i = 0; i < masks.size(); ++i) {
        const Jet w = W.factor(f.k, masks[i], x);
        r.c[i] = f.c[i] * (divide ? reciprocal(w) : w);
    }
    return r;
}

// d: value from gradients, gradient from Hessians (the result's Hessian is not available).
FormJet d_of(const FormJet& f)
{
    FormJet r{f.n, f.k + 1, std::vector<Jet>(static_cast<std::size_t>(binomial(f.n, f.k + 1)))};
    const auto masks = basis_masks(f.n, f.k);
    for (std::size_t i = 0; i < masks.size(); ++i)
        for (int b = 0; b < f.n; ++b) {
            const int s = wedge_sign(b, masks[i]);
            if (!s) continue;
            Jet& o = r.c[static_cast<std::size_t>(component_index(f.n, masks[i] | (1u << b)))];
            o.v += s * f.c[i].g[b];
            for (int e = 0; e < 3; ++e) o.g[e] += s * f.c[i].H[b][e];
        }
    return r;
}

// delta = -sum_b i_{e_b} d_b, as ManufacturedForm::codifferential().
FormJet delta_of(const FormJet& f)
{
    FormJet r{f.n, f.k - 1, std::vector<Jet>(static_cast<std::size_t>(binomial(f.n, f.k - 1)))};
    const auto masks = basis_masks(f.n, f.k);
    for (std::size_t i = 0; i < masks.size(); ++i)
        for (int b = 0; b < f.n; ++b) {
            if (!has_axis(masks[i], b)) continue;
            const unsigned rest = masks[i] & ~(1u << b);
            const int s = -wedge_sign(b, rest);
            Jet& o = r.c[static_cast<std::size_t>(component_index(f.n, rest))];
            o.v += s * f.c[i].g[b];
            for (int e = 0; e < 3; ++e) o.g[e] += s * f.c[i].H[b][e];
        }
    return r;
}

// Component values of the Hodge star of f.
void star_values(const FormJet& f, std::span<Scalar> out)
{
    const unsigned all = (1u << f.n) - 1u;
    const auto masks = basis_masks(f.n, f.k);
    for (std::size_t i = 0; i < masks.size(); ++i)
        out[static_cast<std::size_t>(component_index(f.n, all & ~masks[i]))] = star_sign(f.n, masks[i]) * f.c[i].v;
}

void values(const FormJet& f, std::span<Scalar> out)
{
    for (std::size_t i = 0; i < f.c.size(); ++i) out[i] = f.c[i].v;
}

} // namespace

WeightedExact::WeightedExact(ManufacturedForm u, std::shared_ptr<const Weights> weights)
    : u_(std::move(u)), w_(weights ? std::move(weights) : std::make_shared<const Weights>())
{
}

declib::FieldKind WeightedExact::field_kind(int j) const noexcept
{
    return u_.dimension() == 2 && j == 1 ? declib::FieldKind::OneForm : declib::FieldKind::Components;
}

declib::FormFunction WeightedExact::function() const { return u_.function(); }

declib::FormFunction WeightedExact::d() const { return u_.d().function(); }

declib::FormFunction WeightedExact::codifferential() const
{
    if (!w_->active()) return u_.codifferential().function();
    return [u = u_, W = w_](std::span<const Real> x, std::span<Scalar> v) {
        const FormJet s = scale(*W, delta_of(scale(*W, jet_of(u, x.data()), x.data(), false)), x.data(), true);
        values(s, v);
    };
}

declib::FormFunction WeightedExact::star() const
{
    if (!w_->active()) return u_.star().function();
    return [u = u_, W = w_](std::span<const Real> x, std::span<Scalar> v) {
        star_values(scale(*W, jet_of(u, x.data()), x.data(), false), v);
    };
}

declib::FormFunction WeightedExact::star_d() const
{
    if (!w_->active()) return u_.d().star().function();
    return [u = u_, W = w_](std::span<const Real> x, std::span<Scalar> v) {
        star_values(scale(*W, d_of(jet_of(u, x.data())), x.data(), false), v);
    };
}

declib::FormFunction WeightedExact::laplacian() const
{
    if (!w_->active()) return u_.laplacian().function();
    return [u = u_, W = w_](std::span<const Real> x, std::span<Scalar> v) {
        const int n = u.dimension(), k = u.degree();
        const FormJet uj = jet_of(u, x.data());
        std::fill(v.begin(), v.end(), Scalar(0));
        if (k < n) {
            // w_k^{-1} delta(w_{k+1} du)
            const FormJet t = scale(*W, delta_of(scale(*W, d_of(uj), x.data(), false)), x.data(), true);
            for (std::size_t i = 0; i < t.c.size(); ++i) v[i] += t.c[i].v;
        }
        if (k > 0) {
            // d(w_{k-1}^{-1} delta(w_k u))
            const FormJet t = d_of(scale(*W, delta_of(scale(*W, uj, x.data(), false)), x.data(), true));
            for (std::size_t i = 0; i < t.c.size(); ++i) v[i] += t.c[i].v;
        }
    };
}

} // namespace hodge
