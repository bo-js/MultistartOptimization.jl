####
#### Lightweight append-only JSONL checkpointing and resume support.
####

# --- Minimal RFC 8259 JSON writer and parser (stdlib-only) ---

function _json_write_string(io::IO, s::AbstractString)
    write(io, UInt8('"'))
    for c in s
        if c == '"'
            write(io, "\\\"")
        elseif c == '\\'
            write(io, "\\\\")
        elseif c == '\b'
            write(io, "\\b")
        elseif c == '\f'
            write(io, "\\f")
        elseif c == '\n'
            write(io, "\\n")
        elseif c == '\r'
            write(io, "\\r")
        elseif c == '\t'
            write(io, "\\t")
        elseif UInt32(c) < 0x20
            write(io, "\\u00")
            write(io, string(UInt8(c); base = 16, pad = 2))
        else
            print(io, c)
        end
    end
    write(io, UInt8('"'))
    return nothing
end

_json_write(io::IO, ::Nothing) = (write(io, "null"); return nothing)
_json_write(io::IO, b::Bool) = (write(io, b ? "true" : "false"); return nothing)
_json_write(io::IO, n::Integer) = (print(io, n); return nothing)
_json_write(io::IO, s::AbstractString) = _json_write_string(io, s)

function _json_write(io::IO, x::AbstractFloat)
    if isnan(x)
        write(io, "\"NaN\"")
    elseif x == Inf
        write(io, "\"Inf\"")
    elseif x == -Inf
        write(io, "\"-Inf\"")
    else
        print(io, repr(Float64(x)))
    end
    return nothing
end

function _json_write(io::IO, xs::AbstractVector)
    write(io, UInt8('['))
    for (i, x) in enumerate(xs)
        i > 1 && write(io, UInt8(','))
        _json_write(io, x)
    end
    write(io, UInt8(']'))
    return nothing
end

function _json_write_field(io::IO, key::String, val; first::Bool = false)
    !first && write(io, UInt8(','))
    _json_write_string(io, key)
    write(io, UInt8(':'))
    _json_write(io, val)
    return nothing
end

mutable struct _JsonParser
    bytes::Vector{UInt8}
    pos::Int
    depth::Int
    max_depth::Int
end

function _skip_ws!(p::_JsonParser)
    n = length(p.bytes)
    while p.pos ≤ n
        b = p.bytes[p.pos]
        if b == 0x20 || b == 0x09 || b == 0x0a || b == 0x0d
            p.pos += 1
        else
            break
        end
    end
    return nothing
end

function _parse_hex4!(p::_JsonParser)::UInt16
    if p.pos + 3 > length(p.bytes)
        throw(ArgumentError("Unexpected end of JSON string in \\u escape"))
    end
    val = UInt16(0)
    for _ in 1:4
        b = p.bytes[p.pos]
        p.pos += 1
        digit = if 0x30 ≤ b ≤ 0x39
            b - 0x30
        elseif 0x41 ≤ b ≤ 0x46
            b - 0x41 + 0x0a
        elseif 0x61 ≤ b ≤ 0x66
            b - 0x61 + 0x0a
        else
            throw(ArgumentError("Invalid hex digit in \\u escape"))
        end
        val = (val << 4) | UInt16(digit)
    end
    return val
end

function _parse_string!(p::_JsonParser)::String
    n = length(p.bytes)
    (p.pos > n || p.bytes[p.pos] != UInt8('"')) &&
        throw(ArgumentError("Expected '\"' at byte $(p.pos)"))
    p.pos += 1
    buf = IOBuffer()
    while p.pos ≤ n
        b = p.bytes[p.pos]
        if b == UInt8('"')
            p.pos += 1
            return String(take!(buf))
        elseif b == UInt8('\\')
            p.pos += 1
            p.pos > n && throw(ArgumentError("Unterminated JSON string escape"))
            esc = p.bytes[p.pos]
            p.pos += 1
            if esc == UInt8('"')
                write(buf, UInt8('"'))
            elseif esc == UInt8('\\')
                write(buf, UInt8('\\'))
            elseif esc == UInt8('/')
                write(buf, UInt8('/'))
            elseif esc == UInt8('b')
                write(buf, UInt8('\b'))
            elseif esc == UInt8('f')
                write(buf, UInt8('\f'))
            elseif esc == UInt8('n')
                write(buf, UInt8('\n'))
            elseif esc == UInt8('r')
                write(buf, UInt8('\r'))
            elseif esc == UInt8('t')
                write(buf, UInt8('\t'))
            elseif esc == UInt8('u')
                u1 = _parse_hex4!(p)
                if 0xd800 ≤ u1 ≤ 0xdbff
                    # High surrogate: must be followed by low surrogate \uDC00..\uDFFF.
                    if p.pos + 1 > n || p.bytes[p.pos] != UInt8('\\') ||
                       p.bytes[p.pos + 1] != UInt8('u')
                        throw(
                            ArgumentError("Unpaired UTF-16 high surrogate in JSON string"),
                        )
                    end
                    p.pos += 2
                    u2 = _parse_hex4!(p)
                    if !(0xdc00 ≤ u2 ≤ 0xdfff)
                        throw(ArgumentError("Invalid UTF-16 low surrogate in JSON string"))
                    end
                    cp = 0x10000 + ((UInt32(u1) - 0xd800) << 10) + (UInt32(u2) - 0xdc00)
                    print(buf, Char(cp))
                elseif 0xdc00 ≤ u1 ≤ 0xdfff
                    throw(ArgumentError("Unpaired UTF-16 low surrogate in JSON string"))
                else
                    print(buf, Char(u1))
                end
            else
                throw(ArgumentError("Invalid JSON escape sequence"))
            end
        elseif b < 0x20
            throw(ArgumentError("Unescaped control character in JSON string"))
        else
            write(buf, b)
            p.pos += 1
        end
    end
    throw(ArgumentError("Unterminated JSON string"))
end

function _parse_number!(p::_JsonParser)::Union{Int64, Float64}
    n = length(p.bytes)
    start = p.pos
    is_float = false
    if p.pos ≤ n && p.bytes[p.pos] == UInt8('-')
        p.pos += 1
    end
    p.pos > n && throw(ArgumentError("Invalid JSON number at byte $start"))
    if p.bytes[p.pos] == UInt8('0')
        p.pos += 1
    elseif 0x31 ≤ p.bytes[p.pos] ≤ 0x39
        p.pos += 1
        while p.pos ≤ n && 0x30 ≤ p.bytes[p.pos] ≤ 0x39
            p.pos += 1
        end
    else
        throw(ArgumentError("Invalid JSON number at byte $start"))
    end
    if p.pos ≤ n && p.bytes[p.pos] == UInt8('.')
        is_float = true
        p.pos += 1
        (p.pos > n || !(0x30 ≤ p.bytes[p.pos] ≤ 0x39)) &&
            throw(ArgumentError("Expected digit after '.' in JSON number"))
        while p.pos ≤ n && 0x30 ≤ p.bytes[p.pos] ≤ 0x39
            p.pos += 1
        end
    end
    if p.pos ≤ n && (p.bytes[p.pos] == UInt8('e') || p.bytes[p.pos] == UInt8('E'))
        is_float = true
        p.pos += 1
        if p.pos ≤ n && (p.bytes[p.pos] == UInt8('+') || p.bytes[p.pos] == UInt8('-'))
            p.pos += 1
        end
        (p.pos > n || !(0x30 ≤ p.bytes[p.pos] ≤ 0x39)) &&
            throw(ArgumentError("Expected digit in JSON number exponent"))
        while p.pos ≤ n && 0x30 ≤ p.bytes[p.pos] ≤ 0x39
            p.pos += 1
        end
    end
    num_str = String(p.bytes[start:(p.pos - 1)])
    if !is_float
        v = tryparse(Int64, num_str)
        v !== nothing && return v
    end
    f = tryparse(Float64, num_str)
    f === nothing && throw(ArgumentError("Failed to parse JSON number: $num_str"))
    return f
end

function _parse_literal!(p::_JsonParser, lit::String, val)
    n = length(p.bytes)
    m = ncodeunits(lit)
    if p.pos + m - 1 > n
        throw(ArgumentError("Unexpected end of JSON while expecting '$lit'"))
    end
    for i in 1:m
        if p.bytes[p.pos + i - 1] != codeunit(lit, i)
            throw(ArgumentError("Unexpected token in JSON at byte $(p.pos)"))
        end
    end
    p.pos += m
    return val
end

function _parse_array!(p::_JsonParser)::Vector{Any}
    p.pos += 1  # consume '['
    p.depth += 1
    p.depth > p.max_depth && throw(ArgumentError("JSON nesting depth exceeded"))
    arr = Any[]
    _skip_ws!(p)
    n = length(p.bytes)
    if p.pos ≤ n && p.bytes[p.pos] == UInt8(']')
        p.pos += 1
        p.depth -= 1
        return arr
    end
    while true
        push!(arr, _parse_value!(p))
        _skip_ws!(p)
        p.pos > n && throw(ArgumentError("Unterminated JSON array"))
        b = p.bytes[p.pos]
        if b == UInt8(']')
            p.pos += 1
            p.depth -= 1
            return arr
        elseif b == UInt8(',')
            p.pos += 1
            _skip_ws!(p)
        else
            throw(ArgumentError("Expected ',' or ']' in JSON array at byte $(p.pos)"))
        end
    end
end

function _parse_object!(p::_JsonParser)::Dict{String, Any}
    p.pos += 1  # consume '{'
    p.depth += 1
    p.depth > p.max_depth && throw(ArgumentError("JSON nesting depth exceeded"))
    obj = Dict{String, Any}()
    _skip_ws!(p)
    n = length(p.bytes)
    if p.pos ≤ n && p.bytes[p.pos] == UInt8('}')
        p.pos += 1
        p.depth -= 1
        return obj
    end
    while true
        _skip_ws!(p)
        key = _parse_string!(p)
        _skip_ws!(p)
        (p.pos > n || p.bytes[p.pos] != UInt8(':')) &&
            throw(ArgumentError("Expected ':' after JSON object key at byte $(p.pos)"))
        p.pos += 1
        val = _parse_value!(p)
        obj[key] = val
        _skip_ws!(p)
        p.pos > n && throw(ArgumentError("Unterminated JSON object"))
        b = p.bytes[p.pos]
        if b == UInt8('}')
            p.pos += 1
            p.depth -= 1
            return obj
        elseif b == UInt8(',')
            p.pos += 1
        else
            throw(ArgumentError("Expected ',' or '}' in JSON object at byte $(p.pos)"))
        end
    end
end

function _parse_value!(p::_JsonParser)
    _skip_ws!(p)
    p.pos > length(p.bytes) && throw(ArgumentError("Unexpected end of JSON input"))
    b = p.bytes[p.pos]
    if b == UInt8('{')
        return _parse_object!(p)
    elseif b == UInt8('[')
        return _parse_array!(p)
    elseif b == UInt8('"')
        return _parse_string!(p)
    elseif b == UInt8('t')
        return _parse_literal!(p, "true", true)
    elseif b == UInt8('f')
        return _parse_literal!(p, "false", false)
    elseif b == UInt8('n')
        return _parse_literal!(p, "null", nothing)
    elseif b == UInt8('-') || (0x30 ≤ b ≤ 0x39)
        return _parse_number!(p)
    else
        hex = string(b; base = 16)
        throw(ArgumentError("Unexpected byte 0x$hex at position $(p.pos)"))
    end
end

function _json_parse(s::AbstractString; max_depth::Int = 64)
    p = _JsonParser(Vector{UInt8}(codeunits(String(s))), 1, 0, max_depth)
    val = _parse_value!(p)
    _skip_ws!(p)
    if p.pos ≤ length(p.bytes)
        throw(ArgumentError("Trailing characters in JSON at byte $(p.pos)"))
    end
    return val
end

# --- Checkpoint record types and helpers ---

struct _Stage1Record
    index::Int
    source::String
    location::Vector{Float64}
    value::Float64
    ok::Bool
    error::Union{Nothing, String}
    worker::Int
    elapsed_s::Float64
end

struct _Stage2Record
    index::Int
    theta::Float64
    start_location::Vector{Float64}
    location::Union{Nothing, Vector{Float64}}
    value::Union{Nothing, Float64}
    ok::Bool
    ret::Union{Nothing, String}
    error::Union{Nothing, String}
    worker::Int
    elapsed_s::Float64
end

struct _CheckpointState
    stage1::Dict{Int, _Stage1Record}
    stage2::Dict{Int, _Stage2Record}
end

function _CheckpointState()
    return _CheckpointState(Dict{Int, _Stage1Record}(), Dict{Int, _Stage2Record}())
end

struct _CheckpointWriter
    path::String
    io::IOStream
    lock::ReentrantLock
end

function _utc_timestamp()::String
    fmt = Dates.dateformat"yyyy-mm-ddTHH:MM:SS.sss"
    return Dates.format(Dates.now(Dates.UTC), fmt) * "Z"
end

function _require_field(obj::Dict{String, Any}, key::String)
    haskey(obj, key) || throw(ArgumentError("Missing required field '$key' in checkpoint"))
    return obj[key]
end

function _as_int(v, field::String)::Int
    v isa Integer && !(v isa Bool) && return Int(v)
    throw(ArgumentError("Expected integer for checkpoint field '$field', got $(typeof(v))"))
end

function _as_bool(v, field::String)::Bool
    v isa Bool && return v
    throw(ArgumentError("Expected boolean for checkpoint field '$field', got $(typeof(v))"))
end

function _as_string(v, field::String)::String
    v isa String && return v
    throw(ArgumentError("Expected string for checkpoint field '$field', got $(typeof(v))"))
end

function _as_optional_string(v, field::String)::Union{Nothing, String}
    v === nothing && return nothing
    v isa String && return v
    throw(ArgumentError("Expected string or null for checkpoint field '$field'"))
end

function _as_float(v, field::String)::Float64
    if v isa Real && !(v isa Bool)
        return Float64(v)
    elseif v == "Inf"
        return Inf
    elseif v == "-Inf"
        return -Inf
    end
    throw(ArgumentError("Expected number or Inf/-Inf for checkpoint field '$field'"))
end

function _as_float_vector(v, field::String)::Vector{Float64}
    v isa Vector || throw(ArgumentError("Expected array for checkpoint field '$field'"))
    out = Vector{Float64}(undef, length(v))
    for i in eachindex(v)
        out[i] = _as_float(v[i], field)
    end
    return out
end

function _as_float_matrix_rows(v, field::String)::Vector{Vector{Float64}}
    v isa Vector || throw(ArgumentError("Expected array for checkpoint field '$field'"))
    out = Vector{Vector{Float64}}(undef, length(v))
    for i in eachindex(v)
        out[i] = _as_float_vector(v[i], field)
    end
    return out
end

function _write_jsonl_line!(writer::_CheckpointWriter, buf::IOBuffer)
    write(buf, UInt8('\n'))
    bytes = take!(buf)
    lock(writer.lock) do
        write(writer.io, bytes)
        flush(writer.io)
    end
    return nothing
end

function _write_header!(
    writer::_CheckpointWriter,
    lower_bounds::Vector{Float64},
    upper_bounds::Vector{Float64},
    quasirandom_N::Int,
    initial_N::Int,
    theta_min::Float64,
    theta_max::Float64,
    theta_pow::Float64,
    prepend_vecs::Vector{Vector{Float64}};
    checkpoint_version::Int = 1,
)
    buf = IOBuffer()
    write(buf, UInt8('{'))
    _json_write_field(buf, "type", "header"; first = true)
    _json_write_field(buf, "version", checkpoint_version)
    _json_write_field(buf, "dim", length(lower_bounds))
    _json_write_field(buf, "lower_bounds", lower_bounds)
    _json_write_field(buf, "upper_bounds", upper_bounds)
    _json_write_field(buf, "quasirandom_N", quasirandom_N)
    _json_write_field(buf, "initial_N", initial_N)
    _json_write_field(buf, "theta_min", theta_min)
    _json_write_field(buf, "theta_max", theta_max)
    _json_write_field(buf, "theta_pow", theta_pow)
    _json_write_field(buf, "n_prepend", length(prepend_vecs))
    _json_write_field(buf, "prepend_points", prepend_vecs)
    _json_write_field(buf, "timestamp", _utc_timestamp())
    write(buf, UInt8('}'))
    _write_jsonl_line!(writer, buf)
    return nothing
end

function _write_stage1!(
    writer::Union{Nothing, _CheckpointWriter},
    index::Int,
    source::String,
    location::Vector{Float64},
    value::Float64,
    ok::Bool,
    error::Union{Nothing, String},
    worker::Int,
    elapsed_s::Float64,
)
    writer === nothing && return nothing
    buf = IOBuffer()
    write(buf, UInt8('{'))
    _json_write_field(buf, "type", "stage1"; first = true)
    _json_write_field(buf, "index", index)
    _json_write_field(buf, "source", source)
    _json_write_field(buf, "location", location)
    _json_write_field(buf, "value", value)
    _json_write_field(buf, "ok", ok)
    _json_write_field(buf, "error", error)
    _json_write_field(buf, "worker", worker)
    _json_write_field(buf, "elapsed_s", elapsed_s)
    _json_write_field(buf, "timestamp", _utc_timestamp())
    write(buf, UInt8('}'))
    _write_jsonl_line!(writer, buf)
    return nothing
end

function _write_stage2!(
    writer::Union{Nothing, _CheckpointWriter},
    index::Int,
    theta::Float64,
    start_location::Vector{Float64},
    location::Union{Nothing, Vector{Float64}},
    value::Union{Nothing, Float64},
    ok::Bool,
    ret::Union{Nothing, String},
    error::Union{Nothing, String},
    worker::Int,
    elapsed_s::Float64,
)
    writer === nothing && return nothing
    buf = IOBuffer()
    write(buf, UInt8('{'))
    _json_write_field(buf, "type", "stage2"; first = true)
    _json_write_field(buf, "index", index)
    _json_write_field(buf, "theta", theta)
    _json_write_field(buf, "start_location", start_location)
    _json_write_field(buf, "location", location)
    _json_write_field(buf, "value", value)
    _json_write_field(buf, "ok", ok)
    _json_write_field(buf, "ret", ret)
    _json_write_field(buf, "error", error)
    _json_write_field(buf, "worker", worker)
    _json_write_field(buf, "elapsed_s", elapsed_s)
    _json_write_field(buf, "timestamp", _utc_timestamp())
    write(buf, UInt8('}'))
    _write_jsonl_line!(writer, buf)
    return nothing
end

function _close_checkpoint!(writer::Union{Nothing, _CheckpointWriter})
    writer === nothing && return nothing
    lock(writer.lock) do
        isopen(writer.io) && close(writer.io)
    end
    return nothing
end

function _check_header_match(name::String, ckpt_val, cur_val)
    if ckpt_val != cur_val
        throw(
            ArgumentError(
                "Checkpoint header mismatch for `$name`: " *
                "checkpoint has $ckpt_val, current run has $cur_val.",
            ),
        )
    end
    return nothing
end

function _validate_header(
    obj::Dict{String, Any},
    lower_bounds::Vector{Float64},
    upper_bounds::Vector{Float64},
    quasirandom_N::Int,
    initial_N::Int,
    theta_min::Float64,
    theta_max::Float64,
    theta_pow::Float64,
    prepend_vecs::Vector{Vector{Float64}};
    checkpoint_version::Int = 1,
)
    rec_type = _as_string(_require_field(obj, "type"), "type")
    if rec_type != "header"
        throw(
            ArgumentError(
                "First line of checkpoint must have type \"header\", got \"$rec_type\"",
            ),
        )
    end
    ver = _as_int(_require_field(obj, "version"), "version")
    if ver != checkpoint_version
        throw(
            ArgumentError(
                "Unsupported checkpoint version $ver (expected $checkpoint_version)",
            ),
        )
    end
    _check_header_match(
        "dim",
        _as_int(_require_field(obj, "dim"), "dim"),
        length(lower_bounds),
    )
    lb = _as_float_vector(_require_field(obj, "lower_bounds"), "lower_bounds")
    lb == lower_bounds ||
        throw(ArgumentError("Checkpoint header mismatch for `lower_bounds`."))
    ub = _as_float_vector(_require_field(obj, "upper_bounds"), "upper_bounds")
    ub == upper_bounds ||
        throw(ArgumentError("Checkpoint header mismatch for `upper_bounds`."))
    _check_header_match(
        "quasirandom_N",
        _as_int(_require_field(obj, "quasirandom_N"), "quasirandom_N"),
        quasirandom_N,
    )
    _check_header_match(
        "initial_N",
        _as_int(_require_field(obj, "initial_N"), "initial_N"),
        initial_N,
    )
    _check_header_match(
        "theta_min",
        _as_float(_require_field(obj, "theta_min"), "theta_min"),
        theta_min,
    )
    _check_header_match(
        "theta_max",
        _as_float(_require_field(obj, "theta_max"), "theta_max"),
        theta_max,
    )
    _check_header_match(
        "theta_pow",
        _as_float(_require_field(obj, "theta_pow"), "theta_pow"),
        theta_pow,
    )
    _check_header_match(
        "n_prepend",
        _as_int(_require_field(obj, "n_prepend"), "n_prepend"),
        length(prepend_vecs),
    )
    pre_pts = _as_float_matrix_rows(_require_field(obj, "prepend_points"), "prepend_points")
    pre_pts == prepend_vecs ||
        throw(ArgumentError("Checkpoint header mismatch for `prepend_points`."))
    return nothing
end

function _decode_record!(
    state::_CheckpointState,
    obj::Dict{String, Any},
    locations::Vector{Vector{Float64}},
    dim::Int,
    initial_N::Int,
)
    rec_type = _as_string(_require_field(obj, "type"), "type")
    if rec_type == "stage1"
        idx = _as_int(_require_field(obj, "index"), "index")
        if !(1 ≤ idx ≤ length(locations))
            throw(ArgumentError("Stage 1 index $idx out of range 1:$(length(locations))"))
        end
        source = _as_string(_require_field(obj, "source"), "source")
        loc = _as_float_vector(_require_field(obj, "location"), "location")
        length(loc) == dim ||
            throw(ArgumentError("Stage 1 location length $(length(loc)) != $dim"))
        loc == locations[idx] ||
            throw(ArgumentError("Stage 1 location mismatch at index $idx"))
        val = _as_float(_require_field(obj, "value"), "value")
        ok = _as_bool(_require_field(obj, "ok"), "ok")
        err = _as_optional_string(get(obj, "error", nothing), "error")
        worker = _as_int(get(obj, "worker", 1), "worker")
        elapsed_s = _as_float(get(obj, "elapsed_s", 0.0), "elapsed_s")
        state.stage1[idx] = _Stage1Record(idx, source, loc, val, ok, err, worker, elapsed_s)
    elseif rec_type == "stage2"
        idx = _as_int(_require_field(obj, "index"), "index")
        if !(1 ≤ idx ≤ initial_N)
            throw(ArgumentError("Stage 2 index $idx out of range 1:$initial_N"))
        end
        theta = _as_float(_require_field(obj, "theta"), "theta")
        raw_start = _require_field(obj, "start_location")
        start_loc = _as_float_vector(raw_start, "start_location")
        if length(start_loc) != dim
            throw(
                ArgumentError(
                    "Stage 2 start_location length $(length(start_loc)) != $dim",
                ),
            )
        end
        raw_loc = _require_field(obj, "location")
        loc = raw_loc === nothing ? nothing : _as_float_vector(raw_loc, "location")
        if loc !== nothing && length(loc) != dim
            throw(ArgumentError("Stage 2 location length $(length(loc)) != $dim"))
        end
        raw_val = _require_field(obj, "value")
        val = raw_val === nothing ? nothing : _as_float(raw_val, "value")
        if (loc === nothing) != (val === nothing)
            throw(ArgumentError("Inconsistent null location/value in Stage 2 record $idx"))
        end
        ok = _as_bool(_require_field(obj, "ok"), "ok")
        ret = _as_optional_string(get(obj, "ret", nothing), "ret")
        err = _as_optional_string(get(obj, "error", nothing), "error")
        worker = _as_int(get(obj, "worker", 1), "worker")
        elapsed_s = _as_float(get(obj, "elapsed_s", 0.0), "elapsed_s")
        rec = _Stage2Record(
            idx,
            theta,
            start_loc,
            loc,
            val,
            ok,
            ret,
            err,
            worker,
            elapsed_s,
        )
        state.stage2[idx] = rec
    else
        throw(ArgumentError("Unknown checkpoint record type \"$rec_type\""))
    end
    return nothing
end

# Split raw bytes into (line_string, end_offset_after_newline, ended_with_newline) entries.
function _scan_jsonl_lines(bytes::Vector{UInt8})
    lines = Tuple{String, Int, Bool}[]
    n = length(bytes)
    pos = 1
    while pos ≤ n
        nl = findnext(==(UInt8('\n')), bytes, pos)
        if nl === nothing
            line_end = n
            if line_end ≥ pos && bytes[line_end] == UInt8('\r')
                line_end -= 1
            end
            push!(lines, (String(bytes[pos:line_end]), n, false))
            break
        else
            line_end = nl - 1
            if line_end ≥ pos && bytes[line_end] == UInt8('\r')
                line_end -= 1
            end
            push!(lines, (String(bytes[pos:line_end]), nl, true))
            pos = nl + 1
        end
    end
    return lines
end

function _open_or_resume_checkpoint(
    checkpoint_file::Union{Nothing, AbstractString},
    lower_bounds::Vector{Float64},
    upper_bounds::Vector{Float64},
    quasirandom_N::Int,
    initial_N::Int,
    theta_min::Float64,
    theta_max::Float64,
    theta_pow::Float64,
    prepend_vecs::Vector{Vector{Float64}},
    locations::Vector{Vector{Float64}},
)
    state = _CheckpointState()
    if checkpoint_file === nothing
        return (nothing, state)
    end
    path = String(checkpoint_file)
    if !isfile(path) || filesize(path) == 0
        dir = dirname(path)
        !isempty(dir) && mkpath(dir)
        io = open(path, "w")
        writer = _CheckpointWriter(path, io, ReentrantLock())
        try
            _write_header!(
                writer,
                lower_bounds,
                upper_bounds,
                quasirandom_N,
                initial_N,
                theta_min,
                theta_max,
                theta_pow,
                prepend_vecs,
            )
        catch
            close(io)
            rethrow()
        end
        return (writer, state)
    end

    bytes = read(path)
    lines = _scan_jsonl_lines(bytes)
    isempty(lines) && throw(ArgumentError("Checkpoint file $path is empty or unreadable"))

    # Line 1 must be a valid matching header.
    header_str, header_end, header_has_nl = lines[1]
    parsed_header = try
        _json_parse(header_str)
    catch err
        msg = sprint(showerror, err)
        throw(ArgumentError("Invalid checkpoint header in $path: $msg"))
    end
    parsed_header isa Dict{String, Any} ||
        throw(ArgumentError("Checkpoint header in $path must be a JSON object"))
    _validate_header(
        parsed_header,
        lower_bounds,
        upper_bounds,
        quasirandom_N,
        initial_N,
        theta_min,
        theta_max,
        theta_pow,
        prepend_vecs,
    )

    dim = length(lower_bounds)
    valid_end = header_end
    needs_newline = !header_has_nl
    truncated_tail = false
    n_lines = length(lines)

    for lineno in 2:n_lines
        line_str, line_end, has_nl = lines[lineno]
        is_last = (lineno == n_lines)
        if isempty(strip(line_str))
            if is_last
                # Strip any trailing blank line (with or without newline) so appending
                # never leaves an interior blank line in the JSONL file.
                truncated_tail = true
                continue
            end
            throw(
                ArgumentError(
                    "Unexpected blank line at line $lineno in checkpoint $path",
                ),
            )
        end
        parsed = try
            _json_parse(line_str)
        catch err
            if is_last && !has_nl
                msg = sprint(showerror, err)
                @warn "Ignoring truncated trailing line $lineno in checkpoint file " *
                      "$path: $msg"
                truncated_tail = true
                continue
            else
                throw(
                    ArgumentError(
                        "Corrupted checkpoint record at line $lineno in $path: " *
                        sprint(showerror, err),
                    ),
                )
            end
        end
        if !(parsed isa Dict{String, Any})
            if is_last && !has_nl
                @warn "Ignoring truncated trailing line $lineno in checkpoint file " *
                      "$path: Checkpoint record must be a JSON object"
                truncated_tail = true
                continue
            end
            throw(
                ArgumentError(
                    "Corrupted checkpoint record at line $lineno in $path: " *
                    "Checkpoint record must be a JSON object",
                ),
            )
        end
        try
            _decode_record!(state, parsed, locations, dim, initial_N)
        catch err
            throw(
                ArgumentError(
                    "Corrupted checkpoint record at line $lineno in $path: " *
                    sprint(showerror, err),
                ),
            )
        end
        valid_end = line_end
        needs_newline = !has_nl
    end

    if !isempty(state.stage2) && length(state.stage1) < length(locations)
        throw(
            ArgumentError(
                "Checkpoint $path contains Stage 2 records while Stage 1 is incomplete " *
                "($(length(state.stage1)) of $(length(locations)) completed).",
            ),
        )
    end

    if truncated_tail
        open(path, "r+") do io
            truncate(io, valid_end)
        end
    end

    io = open(path, "a")
    try
        if needs_newline
            write(io, UInt8('\n'))
            flush(io)
        end
    catch
        close(io)
        rethrow()
    end
    writer = _CheckpointWriter(path, io, ReentrantLock())
    return (writer, state)
end
