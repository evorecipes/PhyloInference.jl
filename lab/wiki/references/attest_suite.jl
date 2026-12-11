#!/usr/bin/env julia
# Deterministic attester for PhyloInference.jl test & benchmark receipts (OKF v0.3 §10)
# Usage: julia attest_suite.jl <exit_code> <passed_count> <failed_count>

function attest(exit_code::Int, passed::Int, failed::Int)
    ok = (exit_code == 0) && (failed == 0) && (passed >= 440)
    reason = ok ? "All $passed tests passed with 0 failures." :
                  "Attestation failed: exit_code=$exit_code, passed=$passed, failed=$failed"
    return (ok = ok, reason = reason)
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 3 || (println("Usage: attest_suite.jl <exit_code> <passed> <failed>"); exit(2))
    res = attest(parse(Int, ARGS[1]), parse(Int, ARGS[2]), parse(Int, ARGS[3]))
    println("ok: ", res.ok)
    println("reason: ", res.reason)
    exit(res.ok ? 0 : 1)
end
