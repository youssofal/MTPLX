// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of sampler_law.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _HEADER

constant constexpr uint STRETCH = 128u;
constant constexpr uint ALL = 0xFFFFFFFFu;

// How far below the row's best score a word lies, in steps of 2^-24 nat. Equal scores, equal code.
inline uint law_code(float nats) {
    return nats < 255.0f ? uint(nats * 16777216.0f) : ALL;
}

// A word's score under the stream's bias and penalties. Row `after` follows the drafts 1 to `after`.
template <typename S, typename L, typename H, typename I>
inline float law_score(S scores, uint word, L law, H shape, I ids, uint after, uint vocab) {
    float x = float(scores[word]);
    if (law[7] == 0.0f) return x;
    x += shape[vocab + word];
    float seen = shape[word];
    for (uint j = 1u; j <= after; ++j) {
        if (uint(ids[j]) == word) seen = max(seen, 1.0f) + 1.0f;
    }
    if (seen > 0.0f) x = x > 0.0f ? x / law[6] : x * law[6];
    const float written = max(seen - 1.0f, 0.0f);
    return written > 0.0f ? x - (law[5] * written + law[4]) : x;
}

// A word's probability in a row whose law stands in `line`, as the second kernel wrote it.
template <typename S, typename R, typename L, typename H, typename I>
inline float law_mass(S scores, uint word, R line, L law, H shape, I ids, uint after, uint vocab) {
    const float nats = (as_type<float>(line[0]) - law_score(scores, word, law, shape, ids, after, vocab)) * law[0];
    const uint code = law_code(nats);
    const bool kept = code != ALL && nats <= law[2]
        && (code < line[1] || (code == line[1] && int(word) <= as_type<int>(line[2])));
    return kept ? metal::precise::exp(-nats) * as_type<float>(line[3]) : 0.0f;
}

// END _HEADER

// MARK: - _SCAN

    const uint stretch = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    if (stretch >= STRETCHES) return;
    const uint who = row / WIDTH;
    float x[4];
    float best = -INFINITY;
    bool bad = false;
    for (uint e = 0u; e < 4u; ++e) {
        const uint word = stretch * STRETCH + e * 32u + lane;
        x[e] = word < VOCAB
            ? law_score(logits + (size_t)row * VOCAB, word, law + who * LAW, shape + (size_t)who * 2u * VOCAB,
                        ids + who * WIDTH, row % WIDTH, VOCAB)
            : -INFINITY;
        bad = bad || isnan(x[e]);
        best = max(best, x[e]);
    }
    best = simd_max(best);
    float mass = 0.0f;
    if (best > -INFINITY) {
        for (uint e = 0u; e < 4u; ++e) mass += metal::precise::exp((x[e] - best) * law[who * LAW]);
    }
    mass = simd_sum(mass);
    if (simd_any(bad)) mass = NAN;
    if (lane == 0u) {
        const size_t at = ((size_t)row * STRETCHES + stretch) * 2u;
        stats[at] = best;
        stats[at + 1u] = mass;
    }

// END _SCAN

// MARK: - _LAW

    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint who = row / WIDTH, after = row % WIDTH;
    const auto stat = stats + (size_t)row * STRETCHES * 2u;
    const auto scores = logits + (size_t)row * VOCAB;
    const auto mine = law + who * LAW;
    const auto told = shape + (size_t)who * 2u * VOCAB;
    const auto block = ids + who * WIDTH;
    const float inverse = mine[0], floor_nats = mine[2];

    threadgroup float part[GROUPS];
    float best = -INFINITY;
    for (uint s = tid; s < STRETCHES; s += THREADS) best = max(best, stat[2u * s]);
    best = simd_max(best);
    if (lane == 0u) part[sg] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0u; g < GROUPS; ++g) best = max(best, part[g]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = tid; s < STRETCHES; s += THREADS) {
        if (stat[2u * s] > -INFINITY) total += stat[2u * s + 1u] * metal::precise::exp((stat[2u * s] - best) * inverse);
    }
    total = simd_sum(total);
    if (lane == 0u) part[sg] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = 0.0f;
    for (uint g = 0u; g < GROUPS; ++g) total += part[g];

    const bool fault = !(best > -INFINITY && best < INFINITY && total > 0.0f && total < INFINITY);
    const uint most = (mine[3] > 0.0f && mine[3] < float(VOCAB)) ? uint(mine[3]) : VOCAB;
    const float enough = (mine[1] > 0.0f && mine[1] < 1.0f) ? mine[1] * total : INFINITY;
    // Kept: every word with a code below `cut`, and of those at the cut the ids up to `last`.
    uint cut = ALL, words = VOCAB;
    int last = -1;
    float kept = total;

    threadgroup atomic_uint count[BINS];
    threadgroup atomic_uint low[BINS];
    threadgroup atomic_uint high[BINS];
    threadgroup uint seen[3];
    threadgroup float weight[2];
    threadgroup ushort ties[STRETCHES];
    if (!fault && (most < VOCAB || enough < INFINITY || floor_nats < INFINITY)) {
        // The range looked at, in codes, and the width of its bins: 2^17 (1/128 nat), 2^7, 1.
        uint begin = 0u, range = BINS << 17, shift = 17u, n = 0u;
        float mass = 0.0f;
        while (true) {
            for (uint b = tid; b < BINS; b += THREADS) {
                atomic_store_explicit(&count[b], 0u, memory_order_relaxed);
                atomic_store_explicit(&low[b], 0u, memory_order_relaxed);
                atomic_store_explicit(&high[b], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint end = begin + min(ALL - begin, range);
            const float from = float(begin) * 0x1p-24f;
            for (uint batch = sg; batch * 32u < STRETCHES; batch += GROUPS) {
                const uint s = batch * 32u + lane;
                const bool near = s < STRETCHES && law_code((best - stat[2u * s]) * inverse) < end;
                for (uint left = simd_or(near ? 1u << lane : 0u); left != 0u; left &= left - 1u) {
                    const uint first = (batch * 32u + ctz(left)) * STRETCH;
                    for (uint e = 0u; e < 4u; ++e) {
                        const uint word = first + e * 32u + lane;
                        if (word >= VOCAB) continue;
                        const float nats = (best - law_score(scores, word, mine, told, block, after, VOCAB)) * inverse;
                        const uint code = law_code(nats);
                        if (code < begin || code >= end || nats > floor_nats) continue;
                        const uint b = (code - begin) >> shift;
                        const uint w = uint(metal::precise::exp(from - nats) * 0x1p27f + 0.5f);
                        atomic_fetch_add_explicit(&count[b], 1u, memory_order_relaxed);
                        atomic_fetch_add_explicit(&low[b], w & 0x3FFFu, memory_order_relaxed);
                        atomic_fetch_add_explicit(&high[b], w >> 14, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                const float unit = metal::precise::exp(-from) * 0x1p-27f;
                uint b = 0u, c = 0u;
                float w = 0.0f;
                for (; b < BINS; ++b) {
                    c = atomic_load_explicit(&count[b], memory_order_relaxed);
                    if (c == 0u) continue;
                    w = (float(atomic_load_explicit(&high[b], memory_order_relaxed)) * 16384.0f
                         + float(atomic_load_explicit(&low[b], memory_order_relaxed))) * unit;
                    if (n + c >= most || mass + w >= enough) break;
                    n += c;
                    mass += w;
                }
                seen[0] = b; seen[1] = n; seen[2] = c;
                weight[0] = mass; weight[1] = w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint b = seen[0], group = seen[2];
            n = seen[1];
            mass = weight[0];
            if (b == BINS) {
                // Not in here. A bin whose parts weigh a hair less than it did is kept whole, and
                // what lies behind all the mass 32 bits can tell from the total is never drawn.
                if (shift != 17u || end == ALL || float(end) * 0x1p-24f > floor_nats
                    || mass >= total * (1.0f - 0x1p-22f)) {
                    cut = end; words = n; kept = mass;
                    break;
                }
                begin = end;
                continue;
            }
            begin += b << shift;
            if (shift > 0u) { range = 1u << shift; shift = shift == 17u ? 7u : 0u; continue; }

            // One score, by one word or many: the lowest ids fill what room is left.
            const float each = weight[1] / float(group);
            uint keep = min(most - n, group);
            if (enough < INFINITY) keep = min(keep, uint(clamp(ceil((enough - mass) / each), 1.0f, float(group))));
            cut = begin; words = n + keep; kept = mass + float(keep) * each;
            last = int(VOCAB);
            if (keep == group) break;
            for (uint batch = sg; batch * 32u < STRETCHES; batch += GROUPS) {
                const uint s = batch * 32u + lane;
                const bool near = s < STRETCHES && law_code((best - stat[2u * s]) * inverse) <= begin;
                if (s < STRETCHES) ties[s] = 0;
                for (uint left = simd_or(near ? 1u << lane : 0u); left != 0u; left &= left - 1u) {
                    const uint which = batch * 32u + ctz(left);
                    uint here = 0u;
                    for (uint e = 0u; e < 4u; ++e) {
                        const uint word = which * STRETCH + e * 32u + lane;
                        if (word >= VOCAB) continue;
                        const float nats = (best - law_score(scores, word, mine, told, block, after, VOCAB)) * inverse;
                        here += law_code(nats) == begin && nats <= floor_nats ? 1u : 0u;
                    }
                    here = simd_sum(here);
                    if (which % 32u == lane) ties[which] = ushort(here);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint s = 0u;
                for (; s + 1u < STRETCHES && keep > ties[s]; ++s) keep -= ties[s];
                seen[0] = s; seen[1] = keep;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                uint before = 0u, found = 0u;
                for (uint e = 0u; e < 4u; ++e) {
                    const uint word = seen[0] * STRETCH + e * 32u + lane;
                    uint tied = 0u;
                    if (word < VOCAB) {
                        const float nats = (best - law_score(scores, word, mine, told, block, after, VOCAB)) * inverse;
                        tied = law_code(nats) == begin && nats <= floor_nats ? 1u : 0u;
                    }
                    const uint order = before + simd_prefix_inclusive_sum(tied);
                    found = max(found, simd_max(tied != 0u && order == seen[1] ? word : 0u));
                    before += simd_sum(tied);
                }
                last = int(found);
            }
            break;
        }
    }
    if (tid == 0u) {
        const size_t at = (size_t)row * ROW;
        rows[at] = as_type<uint>(best);
        rows[at + 1u] = cut;
        rows[at + 2u] = as_type<uint>(last);
        rows[at + 3u] = as_type<uint>(1.0f / kept);
        rows[at + 4u] = fault ? 1u : 0u;
        rows[at + 5u] = words;
    }

// END _LAW

// MARK: - _ACCEPT

    const uint who = threadgroup_position_in_grid.x;
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const auto mine = law + who * LAW;
    const auto told = shape + (size_t)who * 2u * VOCAB;
    const auto block = ids + who * WIDTH;
    const size_t first_row = (size_t)who * WIDTH;
    const auto proposed = q_ids + (size_t)who * (WIDTH - 1u) * SUPPORT;
    const auto proposed_mass = q_probs + (size_t)who * (WIDTH - 1u) * SUPPORT;

    threadgroup uint won[2];
    if (sg == 0u) {
        uint n = 0u;
        uint fault = rows[first_row * ROW + 4u];
        for (uint i = 0u; lane == 0u && i + 1u < max(uint(WIDTH), 2u); ++i) odds[who * (max(uint(WIDTH), 2u) - 1u) + i] = 0.0f;
        for (; n + 1u < WIDTH; ++n) {
            const uint word = uint(block[n + 1u]);
            float q = 0.0f;
            for (uint j = lane; j < SUPPORT; j += 32u) {
                q += uint(proposed[n * SUPPORT + j]) == word ? proposed_mass[n * SUPPORT + j] : 0.0f;
            }
            q = simd_sum(q);
            const float p = word < VOCAB
                ? law_mass(logits + (first_row + n) * VOCAB, word, rows + (first_row + n) * ROW, mine, told, block, n, VOCAB)
                : 0.0f;
            const float chance = q > 0.0f ? min(1.0f, p / q) : (p > 0.0f ? 1.0f : 0.0f);
            if (lane == 0u) odds[who * (WIDTH - 1u) + n] = chance;
            if (!(u_accept[who * (WIDTH - 1u) + n] < chance)) break;
            fault |= rows[(first_row + n + 1u) * ROW + 4u];
        }
        if (lane == 0u) { won[0] = n; won[1] = fault; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = won[0];
    const auto line = rows + (first_row + n) * ROW;
    const auto scores = logits + (first_row + n) * VOCAB;
    const auto stat = stats + (first_row + n) * STRETCHES * 2u;
    const auto q_word = proposed + n * SUPPORT;
    const auto q_mass = proposed_mass + n * SUPPORT;
    const float best = as_type<float>(line[0]);
    const bool uncut = line[1] == ALL && !(mine[2] < INFINITY);
    const float u = u_sample[who * FINALS + min(n, uint(FINALS) - 1u)];
    bool rest = n + 1u < WIDTH;  // a rejected draft leaves max(p - q, 0)

    threadgroup float heap[STRETCHES];
    threadgroup float part[GROUPS];
    threadgroup float aim[1];
    threadgroup int pick[1];
    int chosen = 0;
    while (true) {
        float sum = 0.0f;
        for (uint s = sg; s < STRETCHES; s += GROUPS) {
            const float nats = (best - stat[2u * s]) * mine[0];
            float w = 0.0f;
            if (nats <= mine[2] && law_code(nats) != ALL && law_code(nats) <= line[1]) {
                bool drafted = false;
                if (rest) {
                    for (uint j = lane; j < SUPPORT; j += 32u) drafted = drafted || uint(q_word[j]) / STRETCH == s;
                    drafted = simd_any(drafted);
                }
                if (uncut && !drafted) {
                    w = stat[2u * s + 1u] * metal::precise::exp(-nats) * as_type<float>(line[3]);
                } else {
                    for (uint e = 0u; e < 4u; ++e) {
                        const uint word = s * STRETCH + e * 32u + lane;
                        if (word >= VOCAB) continue;
                        float p = law_mass(scores, word, line, mine, told, block, n, VOCAB);
                        if (drafted && p > 0.0f) {
                            for (uint j = 0u; j < SUPPORT; ++j) p -= uint(q_word[j]) == word ? q_mass[j] : 0.0f;
                        }
                        w += max(p, 0.0f);
                    }
                    w = simd_sum(w);
                }
            }
            if (lane == 0u) heap[s] = w;
            sum += w;
        }
        if (lane == 0u) part[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total = 0.0f, run = 0.0f, before = 0.0f;
            for (uint g = 0u; g < GROUPS; ++g) total += part[g];
            const float goal = u * total;
            uint team = 0u;
            // The part the goal lies in, or the last one that has any mass when rounding puts the goal behind all.
            for (uint g = 0u; g < GROUPS; ++g) {
                if (!(part[g] > 0.0f)) continue;
                team = g;
                before = run;
                run += part[g];
                if (run > goal) break;
            }
            run = before;
            pick[0] = -1;
            for (uint s = team; s < STRETCHES; s += GROUPS) {
                if (!(heap[s] > 0.0f)) continue;
                pick[0] = int(s);
                before = run;
                run += heap[s];
                if (run > goal) break;
            }
            aim[0] = goal - before;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (pick[0] < 0 && rest) {
            rest = false;  // p and q agree to the last bit: what is left is p itself
            continue;
        }
        if (sg == 0u && pick[0] >= 0) {
            float run = 0.0f;
            int past = -1;
            chosen = -1;
            for (uint e = 0u; e < 4u && chosen < 0; ++e) {
                const uint word = uint(pick[0]) * STRETCH + e * 32u + lane;
                float p = word < VOCAB ? law_mass(scores, word, line, mine, told, block, n, VOCAB) : 0.0f;
                if (rest && p > 0.0f) {
                    for (uint j = 0u; j < SUPPORT; ++j) p -= uint(q_word[j]) == word ? q_mass[j] : 0.0f;
                    p = max(p, 0.0f);
                }
                const float through = run + simd_prefix_inclusive_sum(p);
                const uint hit = simd_min(p > 0.0f && through > aim[0] ? word : ALL);
                if (hit != ALL) chosen = int(hit);
                past = max(past, simd_max(p > 0.0f ? int(word) : -1));
                run += simd_sum(p);
            }
            if (chosen < 0) chosen = max(past, 0);
        }
        break;
    }
    if (tid == 0u) {
        decision[who] = int(n);
        decision[threadgroups_per_grid.x + who] = chosen;
        sound[who] = won[1] == 0u && pick[0] >= 0 ? 1 : 0;
    }

// END _ACCEPT

// MARK: - _PROPOSE

    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const auto mine = law + row * LAW;
    const auto line = rows + row * ROW;
    const auto stat = stats + (size_t)row * STRETCHES * 2u;
    const auto scores = logits + (size_t)row * VOCAB;
    const float best = as_type<float>(line[0]);

    threadgroup uint first[STRETCHES];
    threadgroup uint word[SUPPORT];
    threadgroup float mass[SUPPORT];
    threadgroup int pick[1];
    for (uint s = tid; s < STRETCHES; s += THREADS) first[s] = 0u;
    for (uint i = tid; i < SUPPORT; i += THREADS) { word[i] = ALL; mass[i] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Count the kept words of every stretch, then write them, the lowest id first.
    for (uint turn = 0u; turn < 2u; ++turn) {
        for (uint s = sg; s < STRETCHES; s += GROUPS) {
            const float nats = (best - stat[2u * s]) * mine[0];
            const uint code = law_code(nats);
            if (code == ALL || code > line[1] || nats > mine[2]) continue;
            uint at = turn == 0u ? 0u : first[s];
            for (uint e = 0u; e < 4u; ++e) {
                const uint id = s * STRETCH + e * 32u + lane;
                const float p = id < VOCAB ? law_mass(scores, id, line, mine, shape, ids, 0u, VOCAB) : 0.0f;
                const uint here = p > 0.0f ? 1u : 0u;
                const uint place = at + simd_prefix_exclusive_sum(here);
                if (turn == 1u && here != 0u && place < SUPPORT) { word[place] = id; mass[place] = p; }
                at += simd_sum(here);
            }
            if (turn == 0u && lane == 0u) first[s] = at;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (turn == 0u && tid == 0u) {
            for (uint s = 0u, run = 0u; s < STRETCHES; ++s) { const uint n = first[s]; first[s] = run; run += n; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float total = 0.0f, run = 0.0f;
        for (uint i = 0u; i < SUPPORT; ++i) total += mass[i];
        int chosen = -1;
        for (uint i = 0u; i < SUPPORT; ++i) {
            if (!(mass[i] > 0.0f)) continue;
            chosen = int(i);
            run += mass[i];
            if (run > u[row] * total) break;
        }
        // A row without a number proposes word 0 as a certain one: checked like a copied word.
        if (chosen < 0) { chosen = 0; word[0] = 0u; mass[0] = 1.0f; }
        pick[0] = chosen;
        token[row] = int(word[chosen]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < SUPPORT; i += THREADS) {
        near[row * SUPPORT + i] = int(word[i]);
        chance[row * SUPPORT + i] = mass[i];
    }

// END _PROPOSE
