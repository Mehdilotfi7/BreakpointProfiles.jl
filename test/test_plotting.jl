using BreakpointProfiles
using Test
import Plots as P

@testset "Plots extension with renamed import" begin
    profile = synthetic_profile(
        "x", 1, 1.0, 0.0, 0.8, 1.2, true,
        [0.8, 1.0, 1.2], [1.0, 0.0, 1.0]
    )
    cp_profile = CPProfileResult(1, 20, 2, [18, 19, 20, 21, 22],
                                 [2.0, 1.0, 0.0, 1.0, 2.0], 0.0)
    @test plot_profiles([profile]) !== nothing
    @test plot_profiles([profile]; reference_bounds=([0.9], [1.1])) !== nothing
    @test plot_profiles([profile]; labels=["θ"], relative=false, legend=false,
                        title="profiles") !== nothing
    @test_throws ErrorException plot_profiles([profile]; labels=["a", "b"])
    @test plot_cp_profiles([cp_profile], 3.8414588206941285) !== nothing   # absolute threshold
    @test plot_cp_profiles([cp_profile]) !== nothing                        # own minimum + delta
    @test plot_cp_profiles([cp_profile]; delta=1.5, zoom=false, relative=false,
                           labels=["τ₁"]) !== nothing
    @test plot_profile_panels([profile], [cp_profile]) !== nothing
end

@testset "Confidence-set text in changepoint plots" begin
    ext = Base.get_extension(BreakpointProfiles, :BreakpointProfilesPlotsExt)
    @test ext._format_set([16, 17, 18, 19, 20]) == "{16,…,20}"
    @test ext._format_set([29, 30]) == "{29, 30}"
    @test ext._format_set([18, 19, 20, 22]) == "{18,…,20, 22}"
    @test ext._format_set(Int[]) == "∅"
    @test ext._int_ticks([13, 14, 20, 27]) == collect(13:2:27)
end
