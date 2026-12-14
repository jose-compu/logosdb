#include "fuzz_common.h"

#include <logosdb/logosdb.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

static logosdb_t* g_db = nullptr;
static uint64_t g_count = 0;
static float g_query[4] = {1.f, 0.f, 0.f, 0.f};

extern "C" int LLVMFuzzerInitialize(int* argc, char*** argv)
{
    (void)argc;
    (void)argv;
    return fuzz_seed_database(&g_db, &g_count) ? 0 : 1;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size)
{
    if (size > 256 * 1024 || !g_db)
        return 0;

    logosdb_id_filter_t f{};
    logosdb_id_filter_init(&f);

    std::vector<uint64_t> allow;
    std::vector<uint64_t> deny;

    size_t off = 0;
    if (size > 0)
    {
        uint8_t mode = data[0];
        off = 1;
        size_t cap_allow = std::min((size - off) / 8, size_t{64});
        size_t cap_deny = std::min((size - off) / 8, size_t{64});
        if (mode & 1)
        {
            f.n_allow = cap_allow ? cap_allow : 1;
            f.allow = nullptr;
        }
        else if (cap_allow)
        {
            allow.resize(cap_allow);
            for (size_t i = 0; i < cap_allow; ++i)
            {
                uint64_t v = 0;
                for (int b = 0; b < 8 && off < size; ++b, ++off)
                    v |= static_cast<uint64_t>(data[off]) << (8 * b);
                if (mode & 2)
                    v = g_count + 1;
                allow[i] = v;
            }
            f.allow = allow.data();
            f.n_allow = allow.size();
        }
        if (cap_deny && off < size)
        {
            deny.resize(std::min(cap_deny, (size - off) / 8));
            for (size_t i = 0; i < deny.size(); ++i)
            {
                uint64_t v = 0;
                for (int b = 0; b < 8 && off < size; ++b, ++off)
                    v |= static_cast<uint64_t>(data[off]) << (8 * b);
                deny[i] = v;
            }
            f.deny = deny.data();
            f.n_deny = deny.size();
        }
    }

    char* err = nullptr;
    logosdb_search_result_t* r = logosdb_search_filtered(g_db, g_query, 4, 1, &f, &err);
    if (r)
        logosdb_result_free(r);
    free(err);

    err = nullptr;
    logosdb_search_result_t* plain = logosdb_search(g_db, g_query, 4, 1, &err);
    if (!plain)
    {
        free(err);
        __builtin_trap();
    }
    logosdb_result_free(plain);

    if (logosdb_count(g_db) != g_count)
        __builtin_trap();
    return 0;
}