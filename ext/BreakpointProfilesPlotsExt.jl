module BreakpointProfilesPlotsExt

using BreakpointProfiles
using Plots

const _MARGINS = (left_margin=5Plots.mm, right_margin=3Plots.mm,
                  top_margin=3Plots.mm, bottom_margin=8Plots.mm)
const _EXT_COLOR = :mediumpurple
const _FONTS = (tickfontsize=8, guidefontsize=9, titlefontsize=10, legendfontsize=7,
                background_color_legend=RGBA(1, 1, 1, 0.85), foreground_color_legend=:gray70)

"Integer tick positions (about six) for changepoint times."
function _int_ticks(c)
    lo, hi = extrema(c)
    step = max(1, round(Int, (hi - lo) / 6))
    return collect(lo:step:hi)
end

_grid(n) = (min(4, n), ceil(Int, n / min(4, n)))

function _blank_unused!(fig, n, nrows, ncols)
    for j in (n + 1):(nrows * ncols)
        plot!(fig[j], axis=([], false), grid=false, legend=false)
    end
end

_label(labels, k, default) = labels === nothing ? default : labels[k]

"Compact text for a set of integers: runs of three or more become `a,…,b`."
function _format_set(s::AbstractVector{<:Integer})
    isempty(s) && return "∅"
    v = sort(collect(s))
    parts = String[]
    i = 1
    while i <= length(v)
        j = i
        while j < length(v) && v[j + 1] == v[j] + 1
            j += 1
        end
        if j - i >= 2
            push!(parts, "$(v[i]),…,$(v[j])")
        else
            append!(parts, string.(v[i:j]))
        end
        i = j + 1
    end
    return "{" * join(parts, ", ") * "}"
end

function BreakpointProfiles.plot_profiles(profiles::Vector{ProfileResult}; filename=nothing,
                                          title::String="",
                                          reference_bounds=nothing,
                                          labels=nothing,
                                          relative::Bool=true,
                                          legend::Union{Bool,Symbol}=:top)
    n = length(profiles)
    n == 0 && error("no profiles to plot")
    labels !== nothing && length(labels) != n && error("labels must have one entry per profile")
    ncols, nrows = _grid(n)
    any_extended = reference_bounds !== nothing && any(p -> minimum(p.values) < reference_bounds[1][p.index] ||
                                                         maximum(p.values) > reference_bounds[2][p.index], profiles)
    fig = plot(layout=(nrows, ncols), size=(330 * ncols, 270 * nrows),
               framestyle=:box, grid=true, gridalpha=0.3; _MARGINS...)
    for (i, p) in enumerate(profiles)
        perm = sortperm(p.values)
        vals = p.values[perm]
        base = relative ? p.best_loss : 0.0
        los = p.losses[perm] .- base
        thr = p.threshold - base
        first_panel = legend !== false && i == 1
        use_log = all(vals .> 0) && (maximum(vals) / minimum(vals)) > 10.0
        # confidence interval (gold); with reference bounds, only the part inside
        # them, so that the extension beyond the bounds keeps its own color
        cl, cu = p.ci_lower, p.ci_upper
        if reference_bounds !== nothing
            cl = max(cl, reference_bounds[1][p.index])
            cu = min(cu, reference_bounds[2][p.index])
        end
        if cl < cu
            vspan!(fig[i], [cl, cu], color=:gold, alpha=0.18,
                   linealpha=0, label=first_panel ? "confidence interval" : "")
        end
        if reference_bounds !== nothing
            # shade the part of the profile beyond the original bounds (profile
            # extension) and mark the bounds; only bounds the profile passed are
            # drawn, so that the x axis keeps the range of the profile itself
            rlo, rhi = reference_bounds[1][p.index], reference_bounds[2][p.index]
            vmin, vmax = minimum(vals), maximum(vals)
            vmin < rlo && vspan!(fig[i], [vmin, rlo], color=_EXT_COLOR, alpha=0.25,
                                 linealpha=0, label="")
            vmax > rhi && vspan!(fig[i], [rhi, vmax], color=_EXT_COLOR, alpha=0.25,
                                 linealpha=0, label="")
            passed = [b for b in (rlo, rhi) if vmin < b < vmax]
            isempty(passed) || vline!(fig[i], passed, color=:gray40, ls=:dot, lw=1.2, label="")
        end
        plot!(fig[i], vals, los, seriestype=:path, color=:steelblue, lw=1.2,
              label=first_panel ? "profile" : "")
        scatter!(fig[i], vals, los, markersize=2.5, color=:steelblue,
                 markerstrokewidth=0, label="")
        hline!(fig[i], [thr], color=:crimson, ls=:dash, lw=1.0,
               label=first_panel ? "threshold" : "")
        vline!(fig[i], [p.best_value], color=:darkgreen, ls=:dash, lw=1.2,
               label=first_panel ? "estimate" : "")
        if first_panel && any_extended
            # legend entries for the extension, which may be in another panel
            scatter!(fig[i], [NaN], [NaN], marker=:rect, markersize=7, color=_EXT_COLOR,
                     alpha=0.35, markerstrokewidth=0, label="beyond original bound")
            plot!(fig[i], [NaN], [NaN], color=:gray40, ls=:dot, lw=1.2, label="original bound")
        end
        left, right = BreakpointProfiles.profile_open_sides(p)
        open = left && right ? " (open on both sides)" : left ? " (open below)" :
               right ? " (open above)" : ""
        plot!(fig[i], xlabel=_label(labels, i, p.parameter) * open,
              ylabel=relative ? "Δ loss" : "loss",
              xscale=use_log ? :log10 : :identity,
              legend=first_panel ? (legend === true ? :top : legend) : false; _FONTS...)
    end
    _blank_unused!(fig, n, nrows, ncols)
    isempty(title) || plot!(fig, plot_title=title, plot_titlefontsize=11)
    filename !== nothing && savefig(fig, filename)
    return fig
end

function BreakpointProfiles.plot_cp_profiles(cp_profiles::Vector{CPProfileResult},
                                             threshold::Union{Real,Nothing}=nothing;
                                             filename=nothing,
                                             title::String="",
                                             delta::Real=BreakpointProfiles.CHISQ_95,
                                             labels=nothing,
                                             relative::Bool=true,
                                             zoom::Bool=true,
                                             legend::Union{Bool,Symbol}=:top)
    n = length(cp_profiles)
    n == 0 && error("no changepoint profiles to plot")
    labels !== nothing && length(labels) != n && error("labels must have one entry per profile")
    ncols, nrows = _grid(n)
    fig = plot(layout=(nrows, ncols), size=(360 * ncols, 280 * nrows),
               framestyle=:box, grid=true, gridalpha=0.3; _MARGINS...)
    for (i, cp) in enumerate(cp_profiles)
        thr = threshold === nothing ? cp.best_loss + Float64(delta) : Float64(threshold)
        cs = BreakpointProfiles.cp_confidence_set(cp, thr)
        perm = sortperm(cp.candidate_cps)
        cands = cp.candidate_cps[perm]
        base = relative ? cp.best_loss : 0.0
        los = cp.losses[perm] .- base
        thr_y = thr - base
        first_panel = legend !== false && i == 1
        plot!(fig[i], cands, los, seriestype=:path, color=:steelblue, lw=1.2,
              label=first_panel ? "profile" : "")
        scatter!(fig[i], cands, los, markersize=3, color=:steelblue,
                 markerstrokewidth=0, label="")
        if !isempty(cs.set)
            in_set = [c in cs.set for c in cands]
            scatter!(fig[i], cands[in_set], los[in_set], markersize=5, color=:gold,
                     markerstrokecolor=:black, markerstrokewidth=0.6,
                     label=first_panel ? "confidence set" : "")
        end
        hline!(fig[i], [thr_y], color=:crimson, ls=:dash, lw=1.0,
               label=first_panel ? "threshold" : "")
        vline!(fig[i], [cp.original_cp], color=:darkgreen, ls=:dash, lw=1.5,
               label=first_panel ? "detected" : "")
        notes = String[]
        length(cs.components) > 1 && push!(notes, "$(length(cs.components)) groups")
        (cs.censored_lower || cs.censored_upper) && push!(notes, "reaches window edge")
        head = _label(labels, i, "changepoint $(cp.cp_index)")
        ttl = "$head: CS = $(_format_set(cs.set))" *
              (isempty(notes) ? "" : " (" * join(notes, ", ") * ")")
        margin = thr - cp.best_loss
        lo_y = minimum(filter(isfinite, los); init=0.0)
        ylims = zoom ? (lo_y - 0.1 * margin, lo_y + 5 * margin) : :auto
        plot!(fig[i], xlabel="changepoint time", ylabel=relative ? "Δ loss" : "loss",
              title=ttl, ylims=ylims, xticks=_int_ticks(cands), legend=first_panel ? (legend === true ? :top : legend) : false; _FONTS...)
    end
    _blank_unused!(fig, n, nrows, ncols)
    isempty(title) || plot!(fig, plot_title=title, plot_titlefontsize=11)
    filename !== nothing && savefig(fig, filename)
    return fig
end

function BreakpointProfiles.plot_profile_panels(
    profiles::Vector{ProfileResult}, cp_profiles::Vector{CPProfileResult};
    comparison_profiles::Union{Nothing,Vector{ProfileResult}}=nothing,
    filename=nothing, title::String="Profile-likelihood curves")
    length(profiles) <= 6 || error("plot_profile_panels supports at most six parameters")
    length(cp_profiles) <= 2 || error("plot_profile_panels supports at most two changepoints")
    comparison_profiles !== nothing && length(comparison_profiles) != length(profiles) &&
        error("comparison_profiles must contain the same number of profiles")
    fig = plot(layout=(2, 4), size=(1600, 850), framestyle=:box,
               grid=false, bottom_margin=6Plots.mm)
    for (i, profile) in enumerate(profiles)
        values = profile.values
        losses = profile.losses
        perm = sortperm(values)
        values, losses = values[perm], losses[perm]
        minloss = minimum(losses)
        margin = max(0.08 * (profile.threshold - minloss), 1e-6)
        if profile.identifiable && isfinite(profile.ci_lower) && isfinite(profile.ci_upper)
            width = max(profile.ci_upper - profile.ci_lower, 1e-6)
            xlims = (profile.ci_lower - 1.25width, profile.ci_upper + 1.25width)
            ylims = (minloss - 0.05margin, profile.threshold + 0.35margin)
        else
            xlims = (minimum(values), maximum(values))
            ylims = (minloss - 0.05margin, profile.threshold + 0.35margin)
        end
        plot!(fig[i], xlims=xlims, ylims=ylims, xlabel="parameter value",
              ylabel="loss", title=profile.parameter,
              titlefontsize=9, tickfontsize=7, labelfontsize=8, legend=false)
        xs = collect(range(max(xlims[1], minimum(values)),
                           min(xlims[2], maximum(values)), length=400))
        slope_l = length(values) > 1 ? (losses[2] - losses[1]) / (values[2] - values[1]) : 0.0
        slope_r = length(values) > 1 ? (losses[end] - losses[end - 1]) / (values[end] - values[end - 1]) : 0.0
        ys = [x < values[1] ? losses[1] + slope_l * (x - values[1]) :
              x > values[end] ? losses[end] + slope_r * (x - values[end]) :
              BreakpointProfiles._pchip_eval(values, losses, [x])[1] for x in xs]
        plot!(fig[i], xs, ys, color=:steelblue, lw=1.2, label="")
        scatter!(fig[i], values, losses, color=:steelblue, markersize=2.5, label="")
        hline!(fig[i], [profile.threshold], color=:crimson, ls=:dash, lw=1.0, label="")
        vline!(fig[i], [profile.best_value], color=:darkgreen, ls=:dash, lw=1.0, label="")
        if profile.ci_lower < profile.ci_upper
            vspan!(fig[i], [profile.ci_lower, profile.ci_upper], color=:gold, alpha=0.25, label="")
        end
        if comparison_profiles !== nothing
            other = comparison_profiles[i]
            vals, los = other.values, other.losses
            perm = sortperm(vals)
            vals, los = vals[perm], los[perm]
            slope_l = length(vals) > 1 ? (los[2] - los[1]) / (vals[2] - vals[1]) : 0.0
            slope_r = length(vals) > 1 ? (los[end] - los[end - 1]) / (vals[end] - vals[end - 1]) : 0.0
            other_ys = [x < vals[1] ? los[1] + slope_l * (x - vals[1]) :
                        x > vals[end] ? los[end] + slope_r * (x - vals[end]) :
                        BreakpointProfiles._pchip_eval(vals, los, [x])[1] for x in xs]
            plot!(fig[i], xs, other_ys, color=:seagreen, lw=1.2, label="")
            scatter!(fig[i], vals, los, color=:seagreen, markersize=2.5, label="")
            if other.ci_lower < other.ci_upper
                vspan!(fig[i], [other.ci_lower, other.ci_upper], color=:orange, alpha=0.18, label="")
            end
        end
    end
    for (j, cp) in enumerate(cp_profiles)
        i = length(profiles) + j
        lo, hi, _ = BreakpointProfiles.cp_ci(cp, Float64(cp.best_loss + BreakpointProfiles.CHISQ_95))
        candidates, losses = cp.candidate_cps, cp.losses .- minimum(cp.losses)
        threshold = Float64(BreakpointProfiles.CHISQ_95)
        margin = max(0.1 * threshold, 1e-6)
        plot!(fig[i], candidates, losses, color=:steelblue, lw=1.2,
              xlabel="candidate CP", ylabel="loss", title="CP $(cp.cp_index)",
              titlefontsize=9, tickfontsize=7, labelfontsize=8, legend=false,
              ylims=(-0.05margin, threshold + 0.35margin))
        scatter!(fig[i], candidates, losses, color=:steelblue, markersize=2.5, label="")
        hline!(fig[i], [threshold], color=:crimson, ls=:dash, lw=1.0, label="")
        vline!(fig[i], [cp.original_cp], color=:darkgreen, ls=:dash, lw=1.0, label="")
        if !ismissing(lo) && !ismissing(hi)
            vspan!(fig[i], [lo, hi], color=:gold, alpha=0.25, label="")
        end
    end
    filename !== nothing && savefig(fig, filename)
    return fig
end

end
