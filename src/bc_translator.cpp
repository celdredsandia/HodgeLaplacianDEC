#include "hodge/bc_translator.hpp"

#include <sstream>

#include <declib/forms/form_type.hpp>

namespace hodge {

std::string to_string(Mechanism m)
{
    switch (m) {
    case Mechanism::Periodic: return "periodic";
    case Mechanism::EssentialDofs: return "essential dofs";
    case Mechanism::ImplicitNatural: return "implicit natural";
    case Mechanism::DualBoundaryCells: return "dual boundary cells";
    }
    return "?";
}

std::string explain(Mechanism m)
{
    switch (m) {
    case Mechanism::Periodic: return "The axis is periodic; there is no boundary.";
    case Mechanism::EssentialDofs:
        return "The form's values on boundary cells are constrained (FormSpace::with_essential) and eliminated from "
               "the assembled system (apply_essential); for k >= 1, delta u is also constrained on those cells "
               "(declib::hodge_laplacian builds the Laplacian of the relative cochain complex).";
    case Mechanism::ImplicitNatural:
        return "The form is left unconstrained; the dual boundary cells read by d on the star of the form hold zero, "
               "which imposes tr *u = 0 and tr *du = 0.";
    case Mechanism::DualBoundaryCells:
        return "The extended dual boundary cells hold the form's tangential trace (Form::set_boundary_values, zero "
               "by default), which imposes tr u and, through delta u on the dual complex, tr delta u.";
    }
    return "";
}

std::optional<Mechanism> direct_mechanism(Complex host, BCKind kind) noexcept
{
    if (kind == BCKind::Periodic) return Mechanism::Periodic;
    if (host == Complex::Primal) return kind == BCKind::Essential ? Mechanism::EssentialDofs : Mechanism::ImplicitNatural;
    if (kind == BCKind::Essential) return Mechanism::DualBoundaryCells;
    return std::nullopt;
}

std::vector<declib::EssentialCondition> BCPlan::essential_conditions() const
{
    std::vector<declib::EssentialCondition> c;
    for (const auto& f : faces)
        if (f.mechanism == Mechanism::EssentialDofs) {
            declib::EssentialCondition e;
            e.region = f.region;
            c.push_back(std::move(e));
        }
    return c;
}

declib::SpacePtr BCPlan::solve_space(const declib::DiscreteManifold& M) const
{
    auto V = M.space(solve_type);
    auto c = essential_conditions();
    return c.empty() ? V : V->with_essential(std::move(c));
}

declib::SpacePtr BCPlan::requested_space(const declib::DiscreteManifold& M) const { return M.space(requested_type); }

std::string BCPlan::describe() const
{
    std::ostringstream s;
    s << "form: " << declib::to_string(requested_type) << " in " << dimension << "D, hosted on the "
      << to_string(requested_host) << " complex\n";
    if (hodge_dual)
        s << "solved as: " << declib::to_string(solve_type) << " v = *u on the " << to_string(host)
          << " complex (natural conditions on dual-hosted forms go through the Hodge dual)\n";
    if (faces.empty()) s << "boundary: fully periodic\n";
    for (const auto& f : faces) {
        s << "  " << f.name << ": " << to_string(f.requested);
        if (f.imposed != f.requested) s << " on u = " << to_string(f.imposed) << " on v";
        s << " -> " << to_string(f.mechanism) << "\n";
    }
    return s.str();
}

BCPlan plan_boundary_conditions(const ProblemSpec& spec, const MeshFactory& mesh)
{
    spec.validate();
    BCPlan plan;
    plan.dimension = spec.dimension;
    plan.requested_type = declib::FormType{spec.degree, spec.orientation};
    const Complex u_host = spec.mapping.host(spec.orientation);
    plan.requested_host = u_host;
    const auto parts = mesh.boundary_parts(spec);

    bool dual = false;
    for (const auto& p : parts)
        if (!direct_mechanism(u_host, p.kind)) dual = true;

    plan.hodge_dual = dual;
    plan.solve_type = dual ? declib::FormType{spec.dimension - spec.degree, declib::opposite(spec.orientation)}
                           : plan.requested_type;
    plan.host = spec.mapping.host(plan.solve_type.orientation);
    for (const auto& p : parts) {
        const BCKind imposed = dual ? hodge_dual(p.kind) : p.kind;
        const auto m = direct_mechanism(plan.host, imposed);
        if (!m) throw UnsupportedError("no mechanism for " + to_string(imposed) + " conditions on a form hosted on the " +
                                       to_string(plan.host) + " complex");
        plan.faces.push_back({p.name, p.axis, p.region, p.kind, imposed, *m});
    }
    return plan;
}

std::string bc_table_markdown()
{
    std::ostringstream s;
    s << "| n | k | orientation | grid mapping | host | essential | natural |\n";
    s << "|---|---|---|---|---|---|---|\n";
    for (int n = 1; n <= 3; ++n)
        for (int k = 0; k <= n; ++k)
            for (auto o : {Orientation::Straight, Orientation::Twisted})
                for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                    const Complex host = m.host(o);
                    auto cell = [&](BCKind kind) -> std::string {
                        if (auto mech = direct_mechanism(host, kind)) return to_string(*mech);
                        // Solved for *u: degree n-k, opposite orientation, on the other complex.
                        const auto vm = direct_mechanism(opposite(host), hodge_dual(kind));
                        return "via *u: " + to_string(*vm) + " on " + to_string(opposite(o)) + " " +
                               std::to_string(n - k) + "-form";
                    };
                    s << "| " << n << " | " << k << " | " << to_string(o) << " | " << to_string(m) << " | "
                      << to_string(host) << " | " << cell(BCKind::Essential) << " | " << cell(BCKind::Natural)
                      << " |\n";
                }
    return s.str();
}

} // namespace hodge
