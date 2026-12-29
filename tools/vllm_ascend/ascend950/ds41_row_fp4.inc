// T6 verifier. Each row owns six descriptors, ordered by (expert, route).
// u % 4 selects the FP32 accumulator that rounds once to BF16. Future
// tokens must not change the partition or the number of down-proj splits.
    vector_bool all = asc_create_mask_b32(PAT_ALL), valid;
    vector_int32_t lane, zero, one, expert, high, scale, prod, token, six, start, key_hi, key;
    asc_arange(lane, 0);
    asc_lt_scalar(valid, lane, 36, all);
    asc_duplicate_scalar(zero, 0);
    asc_duplicate_scalar(one, 1);
    asc_loadalign_deintlv(expert, high, ids);
    asc_duplicate_scalar(scale, 43);
    asc_mul(prod, lane, scale, all);
    asc_shiftright_scalar(token, prod, 8, all);
    asc_duplicate_scalar(six, 6);
    asc_mul(start, token, six, all);
    asc_shiftleft_scalar(key_hi, expert, 6, all);
    asc_or(key, key_hi, lane, all);
    // Break ties even on padded rows with repeated dummy experts.
    vector_int32_t u = start;
    vector_int32_t bit = zero;
    #pragma unroll 6
    for (int i = 0; i < 6; ++i) {
        vector_int32_t idx, unmasked, peer, inc, sum, row_id, row_bit, next_bit;
        vector_bool greater, here;
        asc_add_scalar(unmasked, start, i, all);
        asc_select(idx, unmasked, zero, valid);
        asc_gather(peer, key, (vector_uint32_t &)idx);
        asc_gt(greater, key, peer, valid);
        asc_select(inc, one, zero, greater);
        asc_add(sum, u, inc, all);
        u = sum;
        asc_duplicate_scalar(row_id, i);
        asc_duplicate_scalar(row_bit, 1 << (10 + i));
        asc_eq(here, token, row_id, valid);
        asc_select(next_bit, row_bit, bit, here);
        bit = next_bit;
    }
    vector_int32_t count, pos, desc_hi, desc_lo, desc_mid, desc, shifted, ut;
    asc_duplicate_scalar(count, 36);
    asc_shiftleft_scalar(desc_hi, u, 16, all);
    asc_or(desc_lo, expert, bit, all);
    asc_or(desc_mid, desc_hi, desc_lo, all);
    asc_add_scalar(desc, desc_mid, 4194304, all);
    asc_shiftleft_scalar(shifted, u, 3, all);
    asc_or(ut, shifted, token, all);
    asc_storealign(meta + 0, zero, all);
    asc_storealign(meta + 64, zero, all);
    asc_mem_bar(VST_VLD);
    asc_storealign_1st(meta, count);
    asc_add_scalar(pos, u, 1, all);
    asc_scatter(meta, desc, (vector_uint32_t &)pos, valid);
    asc_add_scalar(pos, u, 40, all);
    asc_scatter(meta, lane, (vector_uint32_t &)pos, valid);
    asc_add_scalar(pos, u, 80, all);
    asc_scatter(meta, ut, (vector_uint32_t &)pos, valid);
    asc_mem_bar(VST_VLD);
