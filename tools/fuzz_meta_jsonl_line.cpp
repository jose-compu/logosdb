#include "fuzz_common.h"
#include "line_parse.h"

#include <cstddef>
#include <cstdint>
#include <string>

using logosdb::internal::parse_meta_jsonl_line;

static logosdb_t* g_db = nullptr;
static uint64_t g_count = 0;

extern "C" int LLVMFuzzerInitialize(int* argc, char*** argv)
{
    (void)argc;
    (void)argv;
    return fuzz_seed_database(&g_db, &g_count) ? 0 : 1;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size)
{
    if (size > 256 * 1024)
        return 0;
    std::string s(reinterpret_cast<const char*>(data), size);
    (void)parse_meta_jsonl_line(s);
    if (g_db && logosdb_count(g_db) != g_count)
        __builtin_trap();
    return 0;
}