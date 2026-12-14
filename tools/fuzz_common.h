#pragma once

#include <logosdb/logosdb.h>

#include <cstdint>
#include <filesystem>
#include <string>

inline const char* fuzz_seed_db_path()
{
    return "/tmp/logosdb_fuzz_seed_db";
}

inline bool fuzz_seed_database(logosdb_t** out_db, uint64_t* out_count)
{
    std::filesystem::remove_all(fuzz_seed_db_path());
    logosdb_options_t* o = logosdb_options_create();
    logosdb_options_set_dim(o, 4);
    char* err = nullptr;
    logosdb_t* db = logosdb_open(fuzz_seed_db_path(), o, &err);
    logosdb_options_destroy(o);
    if (!db)
    {
        free(err);
        return false;
    }
    float v[4] = {1.f, 0.f, 0.f, 0.f};
    for (int i = 0; i < 4; ++i)
    {
        v[0] = static_cast<float>(i + 1);
        err = nullptr;
        if (logosdb_put(db, v, 4, "row", nullptr, &err) == UINT64_MAX)
        {
            free(err);
            logosdb_close(db);
            return false;
        }
        free(err);
    }
    *out_db = db;
    *out_count = logosdb_count(db);
    return true;
}