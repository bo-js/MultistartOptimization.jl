using Distributed: myid
using MultistartOptimization
using NLopt: NLopt

function _dist_sphere(x)
    return sum(abs2, x .- 0.25)
end

function _dist_rosenbrock(x)
    s = 0.0
    for i in 1:(length(x) - 1)
        s += 100.0 * abs2(x[i + 1] - abs2(x[i])) + abs2(x[i] - 1.0)
    end
    return s
end

function _dist_slow_local(prob, x)
    sleep(0.25)
    opt = NLopt_local_method(NLopt.LN_BOBYQA)
    return local_minimization(opt, prob, x)
end

struct _CrashS1Obj
    victim_pid::Int
end

function (f::_CrashS1Obj)(x)
    if myid() == f.victim_pid
        exit(1)
    end
    sleep(0.02)
    return sum(abs2, x .- 0.1)
end

function _crash_s2_obj(x)
    return sum(abs2, x .+ 0.2)
end

struct _CrashS2Local
    victim_pid::Int
end

function (lm::_CrashS2Local)(prob, x)
    if myid() == lm.victim_pid
        exit(1)
    end
    sleep(0.05)
    return local_minimization(NLopt_local_method(NLopt.LN_BOBYQA), prob, x)
end

struct _SoloDyingObj
    kill_after::Int
    counter_file::String
end

function (f::_SoloDyingObj)(x)
    n = isfile(f.counter_file) ? parse(Int, read(f.counter_file, String)) : 0
    n += 1
    write(f.counter_file, string(n))
    n > f.kill_after && exit(1)
    return sum(abs2, x)
end

struct _DelayedCrashS2Local
    victim_pid::Int
    kill_after::Int
    counter_file::String
end

function (lm::_DelayedCrashS2Local)(prob, x)
    if myid() == lm.victim_pid
        n = isfile(lm.counter_file) ? parse(Int, read(lm.counter_file, String)) : 0
        n += 1
        write(lm.counter_file, string(n))
        n > lm.kill_after && exit(1)
    end
    sleep(0.05)
    return local_minimization(NLopt_local_method(NLopt.LN_BOBYQA), prob, x)
end

function _dist_slow_sphere(x)
    sleep(0.05)
    return sum(abs2, x .- 0.1)
end

struct _DistCallableSphere
    center::Vector{Float64}
end

function (f::_DistCallableSphere)(x)
    return sum(abs2, x .- f.center)
end
