#include "fuzz_common.h"

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>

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

    const std::string tmp = std::string("/tmp/logosdb_fuzz_vec_") + std::to_string(getpid());
    std::filesystem::remove_all(tmp);
    std::filesystem::create_directories(tmp);
    const std::string vec_path = tmp + "/vectors.bin";
    const size_t n = std::min(size, size_t{256 * 1024});
    int fd = ::open(vec_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (fd >= 0)
    {
        if (n > 0)
            (void)::write(fd, data, n);
        ::close(fd);
    }

    logosdb_options_t* o = logosdb_options_create();
    logosdb_options_set_dim(o, 4);
    char* err = nullptr;
    logosdb_t* opened = logosdb_open(tmp.c_str(), o, &err);
    logosdb_options_destroy(o);
    if (opened)
        logosdb_close(opened);
    free(err);

    std::filesystem::remove_all(tmp);

    if (!g_db || logosdb_count(g_db) != g_count)
        __builtin_trap();
    return 0;
}