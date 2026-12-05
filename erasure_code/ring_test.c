/* SPDX-License-Identifier: BSD-3-Clause */
/* Unit tests for Ring erasure coding. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "erasure_code.h"
#include "ring_internal.h"

#if defined(__linux__) && defined(__aarch64__)
#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#define TEST_ARM_RING 1
#else
#define TEST_ARM_RING 0
#endif

#define CHECK(condition)                                                                           \
        do {                                                                                       \
                if (!(condition)) {                                                                \
                        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);            \
                        exit(1);                                                                   \
                }                                                                                  \
        } while (0)

enum { GUARD = 64, MAX_LEN = 21824 };
#if TEST_ARM_RING
static unsigned long recovery_cases;
#endif

static void
test_row_metadata(void)
{
        const int ks[] = { 4, 8, 10 }, ps[] = { 2, 3, 1 };
        unsigned char row[RING_MAX_K] = { 0 };
        int config, recovery, index;

        CHECK(ring_config_id(6, 2) == -1);
        CHECK(ring_config_parity(3, 4) == 0);
        for (int c = 0; c < 3; c++) {
                CHECK(ring_config_id(ks[c], ps[c]) == c);
                CHECK(ring_config_parity(c, ks[c]) == ps[c]);
                CHECK(ring_config_parity(c, ks[c] + 1) == 0);
                for (int r = 0; r <= 1; r++) {
                        int limit = ks[c] + (r ? 0 : ps[c]);
                        for (int id = 0; id < limit; id++) {
                                memset(row, 0, sizeof(row));
                                row[0] = ring_row_code(c, r, id);
                                CHECK(ring_read_row(row, ks[c], &config, &recovery, &index));
                                CHECK(config == c && recovery == r && index == id);
                        }
                        row[0] = ring_row_code(c, r, limit);
                        CHECK(!ring_read_row(row, ks[c], &config, &recovery, &index));
                }
                row[0] = ring_row_code(c, 0, 0);
                CHECK(!ring_read_row(row, ks[c] + 1, &config, &recovery, &index));
                row[1] = 1;
                CHECK(!ring_read_row(row, ks[c], &config, &recovery, &index));
        }
        memset(row, 0, sizeof(row));
        CHECK(!ring_read_row(row, 4, &config, &recovery, &index));
        row[0] = 0xb0;
        CHECK(!ring_read_row(row, 4, &config, &recovery, &index));
}

/* Compare dispatch with independent scalar GF arithmetic, even for Ring ratios.
 * Cauchy matrices must retain their original meaning when Ring is enabled. */
static void
test_native_fallback(void)
{
        const int ks[] = { 4, 8, 10, 6 }, ps[] = { 2, 3, 1, 2 };
        unsigned char matrix[110], tables[32 * 10 * 3];
        unsigned char input[10][384], actual[3][384];
        unsigned char expected[3][320];
        unsigned char *data[10], *coding[3];
#ifdef EC_ALIGNED_ADDR
        const int length = 256, offset = 0;
#else
        const int length = 259, offset = 1;
#endif

        for (int c = 0; c < 8; c++) {
                int config = c % 4, k = ks[config], p = ps[config];
                if (c < 4) {
                        gf_gen_cauchy1_matrix(matrix, k + p, k);
                } else {
#ifdef ENABLE_RING_PROTOCOL
                        if (config < 3)
                                continue;
#endif
                        gf_gen_rs_matrix(matrix, k + p, k);
                }
                ec_init_tables(k, p, matrix + k * k, tables);
                CHECK(tables[0] == 0);
                for (int s = 0; s < k; s++) {
                        data[s] =
                                (unsigned char *) (((uintptr_t) input[s] + 63) & ~(uintptr_t) 63) +
                                offset;
                        for (int b = 0; b < length; b++)
                                data[s][b] = (unsigned char) (s * 37 + b * 13);
                }
                for (int s = 0; s < p; s++) {
                        coding[s] =
                                (unsigned char *) (((uintptr_t) actual[s] + 63) & ~(uintptr_t) 63) +
                                offset;
                        for (int b = 0; b < length; b++) {
                                unsigned char sum = 0;
                                for (int d = 0; d < k; d++)
                                        sum ^= gf_mul(matrix[(k + s) * k + d], data[d][b]);
                                expected[s][b] = sum;
                        }
                }
                ec_encode_data(length, k, p, tables, data, coding);
                for (int s = 0; s < p; s++)
                        CHECK(memcmp(coding[s], expected[s], (size_t) length) == 0);
#if TEST_ARM_RING
                memset(actual, 0, sizeof(actual));
                ec_encode_data_native(length, k, p, tables, data, coding);
                for (int s = 0; s < p; s++)
                        CHECK(memcmp(coding[s], expected[s], (size_t) length) == 0);
#endif
        }
}

#ifdef ENABLE_RING_PROTOCOL
static void
test_protocol_tables(void)
{
        const int ks[] = { 4, 8, 10 }, ps[] = { 2, 3, 1 };
        unsigned char matrix[110], selected[100], inverse[100], tables[960];
        for (int c = 0; c < 3; c++) {
                int k = ks[c], p = ps[c];
                int config, recovery, index;
                gf_gen_rs_matrix(matrix, k + p, k);
                for (int s = 0; s < k + p; s++) {
                        CHECK(ring_read_row(matrix + s * k, k, &config, &recovery, &index));
                        CHECK(config == c && recovery == 0 && index == s);
                }
                ec_init_tables(k, p, matrix + k * k, tables);
                CHECK(tables[0] == 0x52 && tables[1] == 0x54 && tables[2] == 1);
                CHECK(tables[3] == RING_OP_ENCODE && tables[4] == k && tables[5] == p);
                CHECK(tables[6] == 0 && tables[7] == 0);
                /* Lose the first data shard and include P0 as the last survivor. */
                memcpy(selected, matrix + k, (size_t) k * k);
                CHECK(gf_invert_matrix(selected, inverse, k) == 0);
                ec_init_tables(k, 1, inverse, tables);
                CHECK(tables[3] == RING_OP_DECODE && tables[6] == 1 && tables[8] == 0);
                memcpy(selected, matrix, (size_t) k * k);
                memcpy(selected + k, selected, (size_t) k);
                CHECK(gf_invert_matrix(selected, inverse, k) == -1);
        }
}
#endif

#if TEST_ARM_RING
static void
check_guards(const unsigned char *allocation, int len, int offset)
{
        for (int i = 0; i < GUARD + offset; i++)
                CHECK(allocation[i] == 0xa5);
        for (int i = GUARD + offset + len; i < len + 2 * GUARD + 1; i++)
                CHECK(allocation[i] == 0xa5);
}

static int
bit_count(unsigned int mask)
{
        int count = 0;
        for (; mask; mask >>= 1)
                count += mask & 1;
        return count;
}

static void
test_recovery(int k, int p, int len, int offset, int pattern)
{
        unsigned char *alloc[11], *shards[11], *original[10];
        unsigned char *out_alloc[3], *outputs[3];
#ifdef ENABLE_RING_PROTOCOL
        unsigned char *survivors[10];
        unsigned char matrix[110], inverse[100], selected[100], decode[30];
        unsigned char tables[32 * 10 * 3];
#endif
        unsigned char errors[3];
        uint32_t random = 11;
        printf("Ring %d+%d len=%d offset=%d pattern=%d\n", k, p, len, offset, pattern);
        fflush(stdout);

        for (int s = 0; s < k + p; s++) {
                alloc[s] = malloc((size_t) len + 2 * GUARD + 1);
                CHECK(alloc[s] != NULL);
                memset(alloc[s], 0xa5, (size_t) len + 2 * GUARD + 1);
                shards[s] = alloc[s] + GUARD + offset;
                if (s < k) {
                        original[s] = malloc((size_t) len);
                        CHECK(original[s] != NULL);
                        for (int b = 0; b < len; b++) {
                                random = random * 1664525u + 1013904223u;
                                original[s][b] = pattern == 0   ? 0
                                                 : pattern == 1 ? 255
                                                                : (random >> 24);
                        }
                        memcpy(shards[s], original[s], (size_t) len);
                }
        }
        for (int i = 0; i < p; i++) {
                out_alloc[i] = malloc((size_t) len + 2 * GUARD + 1);
                CHECK(out_alloc[i] != NULL);
                memset(out_alloc[i], 0xa5, (size_t) len + 2 * GUARD + 1);
                outputs[i] = out_alloc[i] + GUARD + offset;
        }
        ring_encode_data(len, k, p, len, shards, shards + k);
        for (int s = 0; s < k + p; s++)
                check_guards(alloc[s], len, offset);
        for (int s = 0; s < k; s++)
                CHECK(memcmp(shards[s], original[s], (size_t) len) == 0);
        /* P0 is an all-one row, independently checked byte by byte. */
        for (int b = 0; b < len; b++) {
                unsigned char sum = 0;
                for (int s = 0; s < k; s++)
                        sum ^= original[s][b];
                CHECK(shards[k][b] == sum);
        }
#ifdef ENABLE_RING_PROTOCOL
        gf_gen_rs_matrix(matrix, k + p, k);
        ec_init_tables(k, p, matrix + k * k, tables);
        CHECK(tables[0] == 0x52 && tables[1] == 0x54 && tables[3] == RING_OP_ENCODE);
        ec_encode_data(len, k, p, tables, shards, outputs);
        for (int i = 0; i < p; i++) {
                CHECK(memcmp(outputs[i], shards[k + i], (size_t) len) == 0);
                check_guards(out_alloc[i], len, offset);
        }
#endif
        for (unsigned int mask = 1; mask < (1u << k); mask++) {
                int n = bit_count(mask), err = 0;
                if (n > p)
                        continue;
                for (int s = 0; s < k; s++) {
                        memcpy(shards[s], original[s], (size_t) len);
                        if (mask & (1u << s)) {
                                errors[err++] = (unsigned char) s;
                                memset(shards[s], 0x5a, (size_t) len);
                        }
                }
                /* Reverse error order to check that outputs follow caller order. */
                if (n > 1) {
                        unsigned char first = errors[0];
                        errors[0] = errors[n - 1];
                        errors[n - 1] = first;
                }
                unsigned char saved_errors[3];
                memcpy(saved_errors, errors, (size_t) n);
                for (int i = 0; i < p; i++)
                        memset(out_alloc[i], 0xa5, (size_t) len + 2 * GUARD + 1);
                ring_decode_data(len, k + p, k, len, shards, errors, n, outputs);
                for (int i = 0; i < n; i++) {
                        CHECK(memcmp(outputs[i], original[saved_errors[i]], (size_t) len) == 0);
                        check_guards(out_alloc[i], len, offset);
                }
#ifdef ENABLE_RING_PROTOCOL
                int input = 0;
                for (int s = 0; s < k + p && input < k; s++) {
                        if (s < k && (mask & (1u << s)))
                                continue;
                        survivors[input] = shards[s];
                        memcpy(selected + input * k, matrix + s * k, (size_t) k);
                        input++;
                }
                CHECK(gf_invert_matrix(selected, inverse, k) == 0);
                for (int i = 0; i < n; i++)
                        memcpy(decode + i * k, inverse + saved_errors[i] * k, (size_t) k);
                ec_init_tables(k, n, decode, tables);
                CHECK(tables[3] == RING_OP_DECODE && tables[6] == n);
                for (int i = 0; i < p; i++)
                        memset(out_alloc[i], 0xa5, (size_t) len + 2 * GUARD + 1);
                ec_encode_data(len, k, n, tables, survivors, outputs);
                for (int i = 0; i < n; i++) {
                        CHECK(memcmp(outputs[i], original[saved_errors[i]], (size_t) len) == 0);
                        check_guards(out_alloc[i], len, offset);
                }
#endif
                recovery_cases++;
        }
        for (int s = 0; s < k + p; s++) {
                check_guards(alloc[s], len, offset);
                free(alloc[s]);
                if (s < k)
                        free(original[s]);
        }
        for (int i = 0; i < p; i++)
                free(out_alloc[i]);
}

#ifdef ENABLE_RING_PROTOCOL
static void
test_matrix_validation(void)
{
        unsigned char matrix[48], selected[16], inverse[16];
        gf_gen_rs_matrix(matrix, 6, 4);
        memcpy(selected, matrix, sizeof(selected));
        CHECK(gf_invert_matrix(selected, inverse, 4) == 0);
        memcpy(selected + 4, selected, 4);
        CHECK(gf_invert_matrix(selected, inverse, 4) == -1); /* Duplicate survivor. */
        memcpy(selected, matrix, sizeof(selected));
        memcpy(selected + 12, matrix + 20, 4);
        CHECK(gf_invert_matrix(selected, inverse, 4) == -1); /* P1 without P0. */
        memcpy(selected, matrix, sizeof(selected));
        selected[5] = 1;
        CHECK(gf_invert_matrix(selected, inverse, 4) == -1); /* Malformed row. */
        memcpy(selected, matrix, sizeof(selected));
        selected[4] = ring_row_code(0, 1, 1);
        CHECK(gf_invert_matrix(selected, inverse, 4) == -1); /* Mixed row types. */
}

static void
invalid_call(int which)
{
        unsigned char matrix[24], tables[256], decode[8] = { 0 };
        unsigned char storage[6][64] = { { 0 } };
        unsigned char *data[4], *coding[2] = { storage[4], storage[5] };
        int len = 64, rows = 2;
        for (int i = 0; i < 4; i++)
                data[i] = storage[i];
        gf_gen_rs_matrix(matrix, 6, 4);
        ec_init_tables(4, 2, matrix + 16, tables);
        switch (which) {
        case 0:
                tables[1] ^= 1;
                break;
        case 1:
                tables[2] = 2;
                break;
        case 2:
                tables[7] = 1;
                break;
        case 3:
                tables[4] = 8;
                break;
        case 4:
                tables[5] = 3;
                break;
        case 5:
                tables[3] = 9;
                break;
        case 6:
                tables[6] = 1;
                break;
        case 7:
                len = -1;
                break;
        case 8:
                rows = 1;
                break;
        case 9:
                data[0] = NULL;
                break;
        case 10:
                coding[0] = NULL;
                break;
        case 11:
                ec_encode_data(64, 4, 2, NULL, data, coding);
                return;
        case 12:
                ec_encode_data(64, 4, 2, tables, NULL, coding);
                return;
        case 13:
                ec_encode_data(64, 4, 2, tables, data, NULL);
                return;
        case 14:
                ec_init_tables(4, 1, matrix + 16, tables);
                return;
        case 15:
                decode[0] = decode[4] = ring_row_code(0, 1, 0);
                ec_init_tables(4, 2, decode, tables);
                return;
        case 16:
                tables[3] = RING_OP_DECODE;
                tables[6] = 2;
                tables[8] = tables[9] = 0;
                break;
        case 17:
                tables[3] = RING_OP_DECODE;
                tables[6] = 2;
                tables[8] = 0;
                tables[9] = 4;
                break;
        case 18:
                tables[3] = RING_OP_DECODE;
                break; /* Zero errors. */
        }
        ec_encode_data(len, 4, rows, tables, data, coding);
}

static void
test_invalid_inputs(void)
{
        for (int which = 0; which < 19; which++) {
                pid_t child = fork();
                int status;
                CHECK(child >= 0);
                if (child == 0) {
                        struct rlimit limit = { 0, 0 };
                        setrlimit(RLIMIT_CORE, &limit);
                        alarm(5);
                        invalid_call(which);
                        _exit(0);
                }
                CHECK(waitpid(child, &status, 0) == child);
                if (!WIFSIGNALED(status) || WTERMSIG(status) != SIGABRT) {
                        fprintf(stderr, "Invalid-input case %d did not abort (status=%d)\n", which,
                                status);
                        exit(1);
                }
        }
        unsigned char matrix[24], tables[256];
        gf_gen_rs_matrix(matrix, 6, 4);
        ec_init_tables(4, 2, matrix + 16, tables);
        ec_encode_data(0, 4, 2, tables, NULL, NULL);
        unsigned char decode[4] = { 0 };
        decode[0] = ring_row_code(0, 1, 0);
        ec_init_tables(4, 1, decode, tables);
        ec_encode_data(0, 4, 1, tables, NULL, NULL);
}
#endif
#endif

int
main(void)
{
        test_row_metadata();
        test_native_fallback();
#ifdef ENABLE_RING_PROTOCOL
        test_protocol_tables();
#endif
#if TEST_ARM_RING
        for (int node_size = -1; node_size <= 0; ++node_size) {
                ring_encode_data(64, 4, 2, node_size, NULL, NULL);
                ring_decode_data(64, 6, 4, node_size, NULL, NULL, 1, NULL);
                ring_encode_data(64, 10, 1, node_size, NULL, NULL);
                ring_decode_data(64, 11, 10, node_size, NULL, NULL, 1, NULL);
        }
        ring_encode_data(64, 8, 3, 0, NULL, NULL);
        ring_decode_data(64, 11, 8, 0, NULL, NULL, 1, NULL);
        CHECK(ring_algorithm_encode(64, 6, 2, NULL, NULL) == -1);
        CHECK(ring_algorithm_decode(64, 6, 2, NULL, NULL, 1, NULL) == -1);
        const int ks[] = { 4, 8, 10 }, ps[] = { 2, 3, 1 };
        const int lengths[] = { 4, 16, 60, 64, 68, 128, 256, 1024, 11904, MAX_LEN };
        for (int c = 0; c < 3; c++)
                for (size_t l = 0; l < sizeof(lengths) / sizeof(lengths[0]); l++)
                        for (int offset = 0; offset <= 1; offset++)
                                for (int pattern = 0; pattern < 3; pattern++)
                                        test_recovery(ks[c], ps[c], lengths[l], offset, pattern);
        /* Unlike 4+2 and 8+3, XOR-only 10+1 accepts arbitrary byte lengths. */
        const int byte_lengths[] = { 1, 3, 15, 17, 31, 33, 127, 129, 255, 257 };
        for (size_t l = 0; l < sizeof(byte_lengths) / sizeof(byte_lengths[0]); l++)
                for (int offset = 0; offset <= 1; offset++)
                        for (int pattern = 0; pattern < 3; pattern++)
                                test_recovery(10, 1, byte_lengths[l], offset, pattern);
#ifdef ENABLE_RING_PROTOCOL
        test_matrix_validation();
        test_invalid_inputs();
#endif
        printf("Ring recovery cases: %lu\n", recovery_cases);
#else
        puts("ARM64 Linux SIMD tests skipped; metadata and native fallback tested.");
#endif
        puts("ring_test: Pass");
        return 0;
}
