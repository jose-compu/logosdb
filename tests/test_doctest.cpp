#include "wal.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"
#include "line_parse.h"

#include <logosdb/logosdb.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace std::string_literals;

// ============================================================================
// Test Helpers
// ============================================================================

static std::string tmp_path(const std::string& name)
{
    return (std::filesystem::temp_directory_path() / name).string();
}

static std::vector<float> unit_vec(int dim, int seed)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(dim);
    float norm = 0.0f;
    for (int i = 0; i < dim; ++i)
    {
        v[i] = dist(rng);
        norm += v[i] * v[i];
    }
    norm = std::sqrt(norm);
    for (int i = 0; i < dim; ++i)
        v[i] /= norm;
    return v;
}

static int run_cli(const std::string& args, std::string& output)
{
    std::string cmd = "./logosdb-cli " + args + " 2>&1";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe)
        return -1;
    char buffer[4096];
    output.clear();
    while (fgets(buffer, sizeof(buffer), pipe))
    {
        output += buffer;
    }
    return pclose(pipe);
}

// ============================================================================
// Test Suite: Core API (storage, db lifecycle)
// ============================================================================

TEST_SUITE("core")
{
    TEST_CASE("core: open and close")
    {
        std::string path = tmp_path("logosdb_test_oc");
        std::filesystem::remove_all(path);

        char* err = nullptr;
        logosdb_options_t* opts = logosdb_options_create();
        logosdb_options_set_dim(opts, 64);
        logosdb_t* db = logosdb_open(path.c_str(), opts, &err);
        logosdb_options_destroy(opts);

        CHECK(db != nullptr);
        CHECK(err == nullptr);
        CHECK(logosdb_count(db) == 0);
        CHECK(logosdb_dim(db) == 64);

        logosdb_close(db);
        std::filesystem::remove_all(path);
    }

    TEST_CASE("core: logosdb_sync")
    {
        std::string path = tmp_path("logosdb_test_sync_api");
        std::filesystem::remove_all(path);

        char* err = nullptr;
        logosdb_options_t* o = logosdb_options_create();
        logosdb_options_set_dim(o, 16);
        logosdb_t* db = logosdb_open(path.c_str(), o, &err);
        logosdb_options_destroy(o);
        CHECK(db != nullptr);
        CHECK(err == nullptr);

        auto v = unit_vec(16, 7777);
        uint64_t id = logosdb_put(db, v.data(), 16, "sync_row", nullptr, &err);
        CHECK(id != UINT64_MAX);
        free(err);
        err = nullptr;

        CHECK(logosdb_sync(db, &err) == 0);
        CHECK(err == nullptr);

        logosdb_close(db);

        {
            logosdb::DB db2(path, {.dim = 16});
            CHECK(db2.count() == 1);
            auto hits = db2.search(unit_vec(16, 7777), 1);
            CHECK(!hits.empty());
            CHECK(hits[0].text == "sync_row");
        }

        std::filesystem::remove_all(path);
    }

    TEST_CASE("core: logosdb_sync rejects null db")
    {
        char* err = nullptr;
        CHECK(logosdb_sync(nullptr, &err) == -1);
        CHECK(err != nullptr);
        free(err);
    }

    TEST_CASE("core: put and search")
    {
        std::string path = tmp_path("logosdb_test_ps");
        std::filesystem::remove_all(path);

        logosdb::DB db(path, {.dim = 64});

        auto v0 = unit_vec(64, 100);
        auto v1 = unit_vec(64, 200);
        auto v2 = unit_vec(64, 300);

        uint64_t id0 = db.put(v0, "fact zero", "2025-01-01T00:00:00Z");
        uint64_t id1 = db.put(v1, "fact one", "2025-02-01T00:00:00Z");
        uint64_t id2 = db.put(v2, "fact two", "2025-03-01T00:00:00Z");

        CHECK(id0 == 0);
        CHECK(id1 == 1);
        CHECK(id2 == 2);
        CHECK(db.count() == 3);

        auto hits = db.search(v0, 3);
        CHECK(!hits.empty());
        CHECK(hits[0].id == 0);
        CHECK(hits[0].text == "fact zero");
        CHECK(hits[0].timestamp == "2025-01-01T00:00:00Z");
        CHECK(hits[0].score > 0.9f);

        std::filesystem::remove_all(path);
    }

    TEST_CASE("core: persistence across reopen")
    {
        std::string path = tmp_path("logosdb_test_persist");
        std::filesystem::remove_all(path);

        auto v0 = unit_vec(64, 400);
        auto v1 = unit_vec(64, 500);

        {
            logosdb::DB db(path, {.dim = 64});
            db.put(v0, "persisted fact A", "2025-04-01T00:00:00Z");
            db.put(v1, "persisted fact B", "2025-05-01T00:00:00Z");
            CHECK(db.count() == 2);
        }

        {
            logosdb::DB db(path, {.dim = 64});
            CHECK(db.count() == 2);

            auto hits = db.search(v0, 2);
            CHECK(!hits.empty());
            CHECK(hits[0].id == 0);
            CHECK(hits[0].text == "persisted fact A");
            CHECK(hits[0].timestamp == "2025-04-01T00:00:00Z");
        }

        std::filesystem::remove_all(path);
    }

    TEST_CASE("core: raw vectors bulk access")
    {
        std::string path = tmp_path("logosdb_test_raw");
        std::filesystem::remove_all(path);

        int dim = 32;
        logosdb::DB db(path, {.dim = dim});

        auto v0 = unit_vec(dim, 600);
        auto v1 = unit_vec(dim, 700);
        db.put(v0);
        db.put(v1);

        size_t n_rows = 0;
        int d = 0;
        auto raw = db.raw_vectors(n_rows, d);
        CHECK(!raw.empty());
        CHECK(n_rows == 2);
        CHECK(d == dim);

        float diff = 0.0f;
        for (int i = 0; i < dim; ++i)
            diff += std::fabs(raw[i] - v0[i]);
        CHECK(diff < 1e-5f);

        diff = 0.0f;
        for (int i = 0; i < dim; ++i)
            diff += std::fabs(raw[dim + i] - v1[i]);
        CHECK(diff < 1e-5f);

        std::filesystem::remove_all(path);
    }

    TEST_CASE("core: many vectors self-retrieval")
    {
        std::string path = tmp_path("logosdb_test_many");
        std::filesystem::remove_all(path);

        int dim = 128;
        int n = 500;
        logosdb::DB db(path, {.dim = dim, .max_elements = 1000});

        std::vector<std::vector<float>> vecs;
        for (int i = 0; i < n; ++i)
        {
            vecs.push_back(unit_vec(dim, i));
            db.put(vecs.back(), "row_" + std::to_string(i));
        }
        CHECK(db.count() == (size_t)n);

        int self_found = 0;
        for (int i = 0; i < n; i += 50)
        {
            auto hits = db.search(vecs[i], 1);
            if (!hits.empty() && hits[0].id == (uint64_t)i)
                ++self_found;
        }
        CHECK(self_found == 10);

        std::filesystem::remove_all(path);
    }

    TEST_CASE("core: search ordering")
    {
        std::string path = tmp_path("logosdb_test_order");
        std::filesystem::remove_all(path);

        int dim = 64;
        logosdb::DB db(path, {.dim = dim});

        auto base = unit_vec(dim, 1000);
        auto close_vec = base;
        close_vec[0] += 0.01f;
        float norm = 0.0f;
        for (int i = 0; i < dim; ++i)
            norm += close_vec[i] * close_vec[i];
        norm = std::sqrt(norm);
        for (int i = 0; i < dim; ++i)
            close_vec[i] /= norm;

        auto far_vec = unit_vec(dim, 2000);

        db.put(far_vec, "far");
        db.put(close_vec, "close");
        db.put(base, "base");

        auto hits = db.search(base, 3);
        CHECK(hits.size() == 3);
        CHECK(hits[0].id == 2);
        CHECK(hits[1].id == 1);
        CHECK(hits[0].score >= hits[1].score);
        CHECK(hits[1].score >= hits[2].score);

        std::filesystem::remove_all(path);
    }

    TEST_CASE("core: top_k limit and clamping")
    {
        std::string path = tmp_path("logosdb_test_topk");
        std::filesystem::remove_all(path);

        int dim = 32;
        logosdb::DB db(path, {.dim = dim});

        for (int i = 0; i < 20; ++i)
            db.put(unit_vec(dim, i + 3000));

        auto hits1 = db.search(unit_vec(dim, 3000), 1);
        CHECK(hits1.size() == 1);

        auto hits5 = db.search(unit_vec(dim, 3000), 5);
        CHECK(hits5.size() == 5);

        auto hits99 = db.search(unit_vec(dim, 3000), 99);
        CHECK(hits99.size() == 20);

        std::filesystem::remove_all(path);
    }

    TEST_CASE("core: empty database search")
    {
        std::string path = tmp_path("logosdb_test_empty_search");
        std::filesystem::remove_all(path);

        logosdb::DB db(path, {.dim = 32});
        auto hits = db.search(unit_vec(32, 5000), 5);
        CHECK(hits.empty());

        std::filesystem::remove_all(path);
    }

    TEST_CASE("core: put without metadata")
    {
        std::string path = tmp_path("logosdb_test_nometa");
        std::filesystem::remove_all(path);

        logosdb::DB db(path, {.dim = 32});
        auto v = unit_vec(32, 6000);
        uint64_t id = db.put(v);
        CHECK(id == 0);

        auto hits = db.search(v, 1);
        CHECK(!hits.empty());
        CHECK(hits[0].text.empty());
        CHECK(hits[0].timestamp.empty());

        std::filesystem::remove_all(path);
    }

    TEST_CASE("core: persistence append after reopen")
    {
        std::string path = tmp_path("logosdb_test_append_reopen");
        std::filesystem::remove_all(path);

        int dim = 32;
        auto v0 = unit_vec(dim, 1200);
        auto v1 = unit_vec(dim, 1300);
        auto v2 = unit_vec(dim, 1400);

        {
            logosdb::DB db(path, {.dim = dim});
            db.put(v0, "first");
            CHECK(db.count() == 1);
        }
        {
            logosdb::DB db(path, {.dim = dim});
            CHECK(db.count() == 1);
            db.put(v1, "second");
            db.put(v2, "third");
            CHECK(db.count() == 3);
        }
        {
            logosdb::DB db(path, {.dim = dim});
            CHECK(db.count() == 3);

            auto hits = db.search(v2, 1);
            CHECK(!hits.empty());
            CHECK(hits[0].id == 2);
            CHECK(hits[0].text == "third");
        }

        std::filesystem::remove_all(path);
    }

    TEST_CASE("core: large dimension (2048)")
    {
        std::string path = tmp_path("logosdb_test_largedim");
        std::filesystem::remove_all(path);

        int dim = 2048;
        logosdb::DB db(path, {.dim = dim, .max_elements = 16});

        auto v0 = unit_vec(dim, 1600);
        auto v1 = unit_vec(dim, 1700);
        db.put(v0, "large dim A");
        db.put(v1, "large dim B");

        CHECK(db.count() == 2);

        auto hits = db.search(v0, 1);
        CHECK(!hits.empty());
        CHECK(hits[0].id == 0);
        CHECK(hits[0].text == "large dim A");

        std::filesystem::remove_all(path);
    }

}  // TEST_SUITE("core")

// ============================================================================
// Test Suite: Metadata
// ============================================================================

TEST_SUITE("metadata")
{
    TEST_CASE("metadata: special characters round-trip")
    {
        std::string path = tmp_path("logosdb_test_special");
        std::filesystem::remove_all(path);

        logosdb::DB db(path, {.dim = 32});
        auto v = unit_vec(32, 7000);

        std::string special = "He said \"hello\"\nand\ttabs\\backslash";
        db.put(v, special, "2025-06-25T00:00:00Z");

        {
            logosdb::DB db2(path, {.dim = 32});
            auto hits = db2.search(v, 1);
            CHECK(!hits.empty());
            CHECK(hits[0].text == special);
        }

        std::filesystem::remove_all(path);
    }

    TEST_CASE("metadata: unicode and escapes")
    {
        std::string path = tmp_path("logosdb_test_unicode");
        std::filesystem::remove_all(path);

        logosdb::DB db(path, {.dim = 32});
        auto v0 = unit_vec(32, 4000);
        auto v1 = unit_vec(32, 4100);
        auto v2 = unit_vec(32, 4200);

        std::string unicode = "Hello \u4e16\u754c \u00e9\u00e0";
        db.put(v0, unicode, "2025-01-01T00:00:00Z");
        db.put(v1, "", "");

        std::string complex_escapes = "Path: C:\\Users\\test\\file.txt\\\"quoted\"";
        db.put(v2, complex_escapes);

        {
            logosdb::DB db2(path, {.dim = 32});
            auto hits0 = db2.search(v0, 1);
            CHECK(!hits0.empty());
            CHECK(hits0[0].text == unicode);

            auto hits1 = db2.search(v1, 1);
            CHECK(!hits1.empty());
            CHECK(hits1[0].text == "");
            CHECK(hits1[0].timestamp == "");

            auto hits2 = db2.search(v2, 1);
            CHECK(!hits2.empty());
            CHECK(hits2[0].text == complex_escapes);
        }

        std::filesystem::remove_all(path);
    }

    TEST_CASE("metadata: JSON edge cases")
    {
        std::string path = tmp_path("logosdb_test_jsonedge");
        std::filesystem::remove_all(path);

        {
            logosdb::DB db(path, {.dim = 32});
            auto v0 = unit_vec(32, 6000);
            auto v1 = unit_vec(32, 6100);
            auto v2 = unit_vec(32, 6200);
            db.put(v0, "unicode: \u4e16\u754c", "2025-01-01T00:00:00Z");
            db.put(v1, "spaced text", "2025-02-02T12:00:00Z");
            db.put(v2, "https://example.com/path", "2025-03-03T00:00:00Z");
            CHECK(db.count() == 3);
        }

        {
            logosdb::DB db(path, {.dim = 32});
            CHECK(db.count() == 3);

            auto v0 = unit_vec(32, 6000);
            auto v1 = unit_vec(32, 6100);
            auto v2 = unit_vec(32, 6200);

            auto hits0 = db.search(v0, 1);
            CHECK(!hits0.empty());
            CHECK(hits0[0].text == "unicode: \u4e16\u754c");

            auto hits1 = db.search(v1, 1);
            CHECK(!hits1.empty());
            CHECK(hits1[0].text == "spaced text");

            auto hits2 = db.search(v2, 1);
            CHECK(!hits2.empty());
            CHECK(hits2[0].text == "https://example.com/path");
        }

        std::filesystem::remove_all(path);
    }

}  // TEST_SUITE("metadata")

// ============================================================================
// Test Suite: Error Handling
// ============================================================================

TEST_SUITE("errors")
{
    TEST_CASE("errors: C API error handling")
    {
        char* err = nullptr;

        logosdb_options_t* opts = logosdb_options_create();
        logosdb_options_set_dim(opts, 0);
        logosdb_t* db = logosdb_open(tmp_path("logosdb_test_err").c_str(), opts, &err);
        CHECK(db == nullptr);
        CHECK(err != nullptr);
        free(err);
        err = nullptr;
        logosdb_options_destroy(opts);

        CHECK(logosdb_count(nullptr) == 0);
        CHECK(logosdb_dim(nullptr) == 0);

        logosdb_search_result_t* r = logosdb_search(nullptr, nullptr, 0, 1, &err);
        CHECK(r == nullptr);
        free(err);
    }

    TEST_CASE("errors: C++ wrapper exception")
    {
        bool caught = false;
        try
        {
            logosdb::DB db(tmp_path("logosdb_test_exc"), {.dim = 0});
        }
        catch (const std::runtime_error& e)
        {
            caught = true;
            CHECK(std::string(e.what()).find("logosdb_open") != std::string::npos);
        }
        CHECK(caught);
    }

    TEST_CASE("errors: dimension mismatch on put")
    {
        std::string path = tmp_path("logosdb_test_dim_put");
        std::filesystem::remove_all(path);

        char* err = nullptr;
        logosdb_options_t* opts = logosdb_options_create();
        logosdb_options_set_dim(opts, 32);
        logosdb_t* db = logosdb_open(path.c_str(), opts, &err);
        logosdb_options_destroy(opts);
        CHECK(db != nullptr);

        auto wrong = unit_vec(64, 8000);
        uint64_t id = logosdb_put(db, wrong.data(), 64, "bad", nullptr, &err);
        CHECK(id == UINT64_MAX);
        CHECK(err != nullptr);
        free(err);
        err = nullptr;

        CHECK(logosdb_count(db) == 0);
        logosdb_close(db);
        std::filesystem::remove_all(path);
    }

    TEST_CASE("errors: dimension mismatch on search")
    {
        std::string path = tmp_path("logosdb_test_dim_search");
        std::filesystem::remove_all(path);

        char* err = nullptr;
        logosdb_options_t* opts = logosdb_options_create();
        logosdb_options_set_dim(opts, 32);
        logosdb_t* db = logosdb_open(path.c_str(), opts, &err);
        logosdb_options_destroy(opts);

        auto v = unit_vec(32, 9000);
        logosdb_put(db, v.data(), 32, "ok", nullptr, &err);

        auto wrong_q = unit_vec(64, 9001);
        logosdb_search_result_t* r = logosdb_search(db, wrong_q.data(), 64, 1, &err);
        CHECK(r == nullptr);
        CHECK(err != nullptr);
        free(err);

        logosdb_close(db);
        std::filesystem::remove_all(path);
    }

    TEST_CASE("errors: result accessor bounds")
    {
        std::string path = tmp_path("logosdb_test_bounds");
        std::filesystem::remove_all(path);

        char* err = nullptr;
        logosdb_options_t* opts = logosdb_options_create();
        logosdb_options_set_dim(opts, 32);
        logosdb_t* db = logosdb_open(path.c_str(), opts, &err);
        logosdb_options_destroy(opts);

        auto v = unit_vec(32, 1100);
        logosdb_put(db, v.data(), 32, "x", nullptr, &err);

        logosdb_search_result_t* r = logosdb_search(db, v.data(), 32, 1, &err);
        CHECK(r != nullptr);
        CHECK(logosdb_result_count(r) == 1);

        CHECK(logosdb_result_id(r, -1) == UINT64_MAX);
        CHECK(logosdb_result_id(r, 5) == UINT64_MAX);
        CHECK(logosdb_result_text(r, -1) == nullptr);
        CHECK(logosdb_result_text(r, 5) == nullptr);
        CHECK(logosdb_result_score(r, 99) == 0.0f);
        CHECK(logosdb_result_timestamp(r, -1) == nullptr);

        CHECK(logosdb_result_count(nullptr) == 0);

        logosdb_result_free(r);
        logosdb_close(db);
        std::filesystem::remove_all(path);
    }

}  // TEST_SUITE("errors")

// ============================================================================
// Test Suite: Delete and Update
// ============================================================================

TEST_SUITE("get_by_id")
{
    TEST_CASE("get: returns embedding and metadata")
    {
        std::string path = tmp_path("logosdb_test_get_basic");
        std::filesystem::remove_all(path);

        int dim = 64;
        logosdb::DB db(path, {.dim = dim});
        auto v0 = unit_vec(dim, 3100);
        auto v1 = unit_vec(dim, 3200);

        db.put(v0, "zero", "2025-01-01T00:00:00Z");
        db.put(v1, "one");

        auto row = db.get(0);
        CHECK(row.id == 0);
        CHECK((int)row.embedding.size() == dim);
        CHECK(row.text == "zero");
        CHECK(row.timestamp == "2025-01-01T00:00:00Z");
        float dot = 0.0f;
        for (int i = 0; i < dim; ++i)
            dot += row.embedding[i] * v0[i];
        CHECK(dot > 0.99f);

        auto row1 = db.get(1);
        CHECK(row1.id == 1);
        CHECK(row1.text == "one");
        CHECK(row1.timestamp.empty());

        std::filesystem::remove_all(path);
    }

    TEST_CASE("get: errors for OOB and tombstoned")
    {
        std::string path = tmp_path("logosdb_test_get_err");
        std::filesystem::remove_all(path);

        logosdb::DB db(path, {.dim = 32});
        db.put(unit_vec(32, 3300), "only");

        char* err = nullptr;
        logosdb_row_t* r = logosdb_get(db.handle(), 99, &err);
        CHECK(r == nullptr);
        CHECK(err != nullptr);
        free(err);
        err = nullptr;

        db.del(0);
        r = logosdb_get(db.handle(), 0, &err);
        CHECK(r == nullptr);
        CHECK(err != nullptr);
        free(err);

        CHECK_THROWS_AS(db.get(0), std::runtime_error);

        std::filesystem::remove_all(path);
    }
}  // TEST_SUITE("get_by_id")

TEST_SUITE("delete_update")
{
    TEST_CASE("delete_update: basic delete")
    {
        std::string path = tmp_path("logosdb_test_delete_basic");
        std::filesystem::remove_all(path);

        int dim = 64;
        logosdb::DB db(path, {.dim = dim});

        auto v0 = unit_vec(dim, 2100);
        auto v1 = unit_vec(dim, 2200);
        auto v2 = unit_vec(dim, 2300);

        db.put(v0, "zero");
        db.put(v1, "one");
        db.put(v2, "two");
        CHECK(db.count() == 3);
        CHECK(db.count_live() == 3);

        db.del(1);
        CHECK(db.count() == 3);
        CHECK(db.count_live() == 2);

        auto hits = db.search(v1, 3);
        bool found = false;
        for (auto& h : hits)
            if (h.id == 1)
                found = true;
        CHECK(!found);

        auto self_hits = db.search(v0, 1);
        CHECK(!self_hits.empty());
        CHECK(self_hits[0].id == 0);

        std::filesystem::remove_all(path);
    }

    TEST_CASE("core: live_ids matches count_live after delete")
    {
        std::string path = tmp_path("logosdb_test_live_ids");
        std::filesystem::remove_all(path);

        int dim = 16;
        logosdb::DB db(path, {.dim = dim});

        db.put(unit_vec(dim, 2110), "a");
        db.put(unit_vec(dim, 2120), "b");
        db.put(unit_vec(dim, 2130), "c");
        CHECK(db.count_live() == 3);

        db.del(1);
        auto ids = db.live_ids();
        CHECK(ids.size() == 2);
        CHECK(db.count_live() == ids.size());
        CHECK(ids[0] == 0);
        CHECK(ids[1] == 2);

        std::filesystem::remove_all(path);
    }

    TEST_CASE("delete_update: delete errors")
    {
        std::string path = tmp_path("logosdb_test_delete_err");
        std::filesystem::remove_all(path);

        logosdb::DB db(path, {.dim = 32});
        auto v0 = unit_vec(32, 2400);
        db.put(v0, "only");

        char* err = nullptr;
        int rc = logosdb_delete(db.handle(), 99, &err);
        CHECK(rc == -1);
        CHECK(err != nullptr);
        free(err);
        err = nullptr;

        rc = logosdb_delete(db.handle(), 0, &err);
        CHECK(rc == 0);
        CHECK(err == nullptr);

        rc = logosdb_delete(db.handle(), 0, &err);
        CHECK(rc == -1);
        CHECK(err != nullptr);
        free(err);

        std::filesystem::remove_all(path);
    }

    TEST_CASE("delete_update: delete persistence")
    {
        std::string path = tmp_path("logosdb_test_delete_persist");
        std::filesystem::remove_all(path);

        int dim = 32;
        auto v0 = unit_vec(dim, 2500);
        auto v1 = unit_vec(dim, 2600);
        auto v2 = unit_vec(dim, 2700);

        {
            logosdb::DB db(path, {.dim = dim});
            db.put(v0, "a");
            db.put(v1, "b");
            db.put(v2, "c");
            db.del(1);
            CHECK(db.count_live() == 2);
        }
        {
            logosdb::DB db(path, {.dim = dim});
            CHECK(db.count() == 3);
            CHECK(db.count_live() == 2);

            auto hits = db.search(v1, 3);
            bool found = false;
            for (auto& h : hits)
                if (h.id == 1)
                    found = true;
            CHECK(!found);

            auto hits_a = db.search(v0, 1);
            CHECK(!hits_a.empty());
            CHECK(hits_a[0].id == 0);
        }

        std::filesystem::remove_all(path);
    }

    TEST_CASE("delete_update: tombstone replay on index rebuild")
    {
        std::string path = tmp_path("logosdb_test_delete_rebuild");
        std::filesystem::remove_all(path);

        int dim = 32;
        auto v0 = unit_vec(dim, 2800);
        auto v1 = unit_vec(dim, 2900);

        {
            logosdb::DB db(path, {.dim = dim});
            db.put(v0, "alpha");
            db.put(v1, "beta");
            db.del(0);
        }

        std::error_code ec;
        std::filesystem::remove(path + "/hnsw.idx", ec);
        CHECK(!ec);

        {
            logosdb::DB db(path, {.dim = dim});
            CHECK(db.count_live() == 1);

            auto hits = db.search(v0, 2);
            bool found = false;
            for (auto& h : hits)
                if (h.id == 0)
                    found = true;
            CHECK(!found);
        }

        std::filesystem::remove_all(path);
    }

    TEST_CASE("delete_update: basic update")
    {
        std::string path = tmp_path("logosdb_test_update");
        std::filesystem::remove_all(path);

        int dim = 64;
        logosdb::DB db(path, {.dim = dim});

        auto v0 = unit_vec(dim, 3100);
        auto v1 = unit_vec(dim, 3200);
        auto v_new = unit_vec(dim, 3300);

        db.put(v0, "old zero");
        db.put(v1, "keep one");
        CHECK(db.count_live() == 2);

        uint64_t new_id = db.update(0, v_new, "new zero", "2025-07-01T00:00:00Z");
        CHECK(new_id == 2);
        CHECK(db.count() == 3);
        CHECK(db.count_live() == 2);

        auto hits_new = db.search(v_new, 1);
        CHECK(!hits_new.empty());
        CHECK(hits_new[0].id == new_id);
        CHECK(hits_new[0].text == "new zero");
        CHECK(hits_new[0].timestamp == "2025-07-01T00:00:00Z");

        auto hits_old = db.search(v0, 3);
        bool old_found = false;
        for (auto& h : hits_old)
            if (h.id == 0)
                old_found = true;
        CHECK(!old_found);

        std::filesystem::remove_all(path);
    }

    TEST_CASE("delete_update: update errors")
    {
        std::string path = tmp_path("logosdb_test_update_err");
        std::filesystem::remove_all(path);

        logosdb::DB db(path, {.dim = 32});
        auto v0 = unit_vec(32, 3400);
        auto v1 = unit_vec(32, 3500);
        db.put(v0, "a");

        char* err = nullptr;
        uint64_t r = logosdb_update(db.handle(), 99, v1.data(), 32, "x", nullptr, &err);
        CHECK(r == UINT64_MAX);
        CHECK(err != nullptr);
        free(err);
        err = nullptr;

        auto wrong = unit_vec(16, 3600);
        r = logosdb_update(db.handle(), 0, wrong.data(), 16, "x", nullptr, &err);
        CHECK(r == UINT64_MAX);
        CHECK(err != nullptr);
        free(err);
        err = nullptr;

        logosdb_delete(db.handle(), 0, &err);
        free(err);
        err = nullptr;
        r = logosdb_update(db.handle(), 0, v1.data(), 32, "x", nullptr, &err);
        CHECK(r == UINT64_MAX);
        CHECK(err != nullptr);
        free(err);

        std::filesystem::remove_all(path);
    }

    TEST_CASE("delete_update: delete and reput independence")
    {
        std::string path = tmp_path("logosdb_test_delete_reput");
        std::filesystem::remove_all(path);

        int dim = 32;
        logosdb::DB db(path, {.dim = dim});

        auto v0 = unit_vec(dim, 3700);
        auto v1 = unit_vec(dim, 3800);

        uint64_t id0 = db.put(v0, "first");
        db.del(id0);

        uint64_t id1 = db.put(v1, "second");
        CHECK(id1 == 1);
        CHECK(db.count() == 2);
        CHECK(db.count_live() == 1);

        auto hits = db.search(v1, 1);
        CHECK(!hits.empty());
        CHECK(hits[0].id == id1);

        std::filesystem::remove_all(path);
    }

}  // TEST_SUITE("delete_update")

// ============================================================================
// Test Suite: WAL and Crash Recovery
// ============================================================================

TEST_SUITE("wal")
{
    TEST_CASE("wal: crash recovery replay")
    {
        std::string path = tmp_path("logosdb_test_wal");
        std::filesystem::remove_all(path);

        {
            logosdb::DB db(path, {.dim = 32});
            auto v0 = unit_vec(32, 7000);
            auto v1 = unit_vec(32, 7100);
            db.put(v0, "first", "2025-01-01T00:00:00Z");
            db.put(v1, "second", "2025-02-01T00:00:00Z");
            CHECK(db.count() == 2);
        }

        {
            int fd = ::open((path + "/wal.log").c_str(), O_RDWR);
            CHECK(fd >= 0);

            ::lseek(fd, 0, SEEK_END);

            uint8_t state = 0;
            ::write(fd, &state, 1);

            uint32_t dim = 32;
            ::write(fd, &dim, 4);

            auto v2 = unit_vec(32, 7200);
            uint32_t vec_bytes = 32 * sizeof(float);
            ::write(fd, &vec_bytes, 4);
            ::write(fd, v2.data(), vec_bytes);

            std::string text = "third (from wal)";
            uint32_t text_len = static_cast<uint32_t>(text.size());
            ::write(fd, &text_len, 4);
            ::write(fd, text.data(), text_len);

            std::string ts = "2025-03-01T00:00:00Z";
            uint32_t ts_len = static_cast<uint32_t>(ts.size());
            ::write(fd, &ts_len, 4);
            ::write(fd, ts.data(), ts_len);

            uint64_t expected_id = 2;
            ::write(fd, &expected_id, 8);

            ::fsync(fd);
            ::close(fd);
        }

        {
            logosdb::DB db(path, {.dim = 32});
            CHECK(db.count() == 3);

            auto v2 = unit_vec(32, 7200);
            auto hits = db.search(v2, 1);
            CHECK(!hits.empty());
            CHECK(hits[0].text == "third (from wal)");
            CHECK(hits[0].id == 2);
        }

        {
            logosdb::DB db(path, {.dim = 32});
            CHECK(db.count() == 3);

            auto v2 = unit_vec(32, 7200);
            auto hits = db.search(v2, 1);
            CHECK(!hits.empty());
            CHECK(hits[0].text == "third (from wal)");
        }

        std::filesystem::remove_all(path);
    }

}  // TEST_SUITE("wal")

// ============================================================================
// Test Suite: Batch Operations
// ============================================================================

TEST_SUITE("batch")
{
    TEST_CASE("batch: basic put_batch")
    {
        std::string path = tmp_path("logosdb_test_batch");
        std::filesystem::remove_all(path);

        {
            logosdb::DB db(path, {.dim = 32});

            int n = 100;
            std::vector<float> embeddings;
            embeddings.reserve(n * 32);
            std::vector<std::string> texts;
            std::vector<std::string> timestamps;

            for (int i = 0; i < n; ++i)
            {
                auto v = unit_vec(32, 8000 + i);
                embeddings.insert(embeddings.end(), v.begin(), v.end());
                texts.push_back("text_" + std::to_string(i));
                timestamps.push_back("2025-01-01T00:00:" + std::to_string(i) + "Z");
            }

            auto ids = db.put_batch(embeddings, n, texts, timestamps);
            CHECK((int)ids.size() == n);
            CHECK(db.count() == (size_t)n);

            for (int i = 0; i < n; ++i)
            {
                CHECK(ids[i] == (uint64_t)i);
            }

            for (int i = 0; i < n; ++i)
            {
                auto v = unit_vec(32, 8000 + i);
                auto hits = db.search(v, 1);
                CHECK(!hits.empty());
                CHECK(hits[0].id == (uint64_t)i);
                CHECK(hits[0].text == "text_" + std::to_string(i));
            }
        }

        {
            logosdb::DB db(path, {.dim = 32});
            CHECK(db.count() == 100);

            auto v50 = unit_vec(32, 8050);
            auto hits = db.search(v50, 1);
            CHECK(!hits.empty());
            CHECK(hits[0].id == 50);
            CHECK(hits[0].text == "text_50");
        }

        std::filesystem::remove_all(path);
    }

    TEST_CASE("batch: empty and edge cases")
    {
        std::string path = tmp_path("logosdb_test_batch_empty");
        std::filesystem::remove_all(path);

        {
            logosdb::DB db(path, {.dim = 32});

            std::vector<float> embeddings;
            auto ids = db.put_batch(embeddings, 0);
            CHECK(ids.empty());
            CHECK(db.count() == 0);

            auto v = unit_vec(32, 9000);
            embeddings = v;
            ids = db.put_batch(embeddings, 1);
            CHECK(ids.size() == 1);
            CHECK(db.count() == 1);

            embeddings.clear();
            for (int i = 0; i < 10; ++i)
            {
                auto v2 = unit_vec(32, 9100 + i);
                embeddings.insert(embeddings.end(), v2.begin(), v2.end());
            }
            ids = db.put_batch(embeddings, 10);
            CHECK(ids.size() == 10);
            CHECK(db.count() == 11);

            auto v_search = unit_vec(32, 9105);
            auto hits = db.search(v_search, 1);
            CHECK(!hits.empty());
            CHECK(hits[0].id == 6);
        }

        std::filesystem::remove_all(path);
    }

    TEST_CASE("batch: chunked WAL-aware put_batch crosses chunk boundary")
    {
        std::string path = tmp_path("logosdb_test_batch_chunked");
        std::filesystem::remove_all(path);
        // Force several small chunks to exercise the chunking path.
        setenv("LOGOSDB_BATCH_CHUNK_SIZE", "64", 1);
        {
            logosdb::DB db(path, {.dim = 16});
            const int n = 257;  // > 4 chunks of 64
            std::vector<float> embeddings;
            embeddings.reserve(n * 16);
            std::vector<std::string> texts;
            texts.reserve(n);
            for (int i = 0; i < n; ++i)
            {
                auto v = unit_vec(16, 20000 + i);
                embeddings.insert(embeddings.end(), v.begin(), v.end());
                texts.push_back("row_" + std::to_string(i));
            }
            auto ids = db.put_batch(embeddings, n, texts);
            CHECK((int)ids.size() == n);
            for (int i = 0; i < n; ++i)
                CHECK(ids[i] == (uint64_t)i);
            CHECK(db.count() == (size_t)n);
            auto s = db.get_stats();
            // No PENDING entries should remain once put_batch returns success.
            CHECK(s.wal_pending == 0u);
        }
        // Reopen — sanity-check WAL replay path did nothing on a clean batch.
        {
            logosdb::DB db(path, {.dim = 16});
            CHECK(db.count() == 257u);
            auto v = unit_vec(16, 20000 + 200);
            auto hits = db.search(v, 1);
            REQUIRE(!hits.empty());
            CHECK(hits[0].id == 200u);
            CHECK(hits[0].text == "row_200");
        }
        unsetenv("LOGOSDB_BATCH_CHUNK_SIZE");
        std::filesystem::remove_all(path);
    }

}  // TEST_SUITE("batch")

// ============================================================================
// Test Suite: Streaming NDJSON import/export (#87)
// ============================================================================

TEST_SUITE("streaming")
{
    TEST_CASE("streaming: ndjson export then import round-trip")
    {
        std::string src = tmp_path("logosdb_test_stream_src");
        std::string dst = tmp_path("logosdb_test_stream_dst");
        std::string ndjson = tmp_path("logosdb_test_stream.ndjson");
        std::filesystem::remove_all(src);
        std::filesystem::remove_all(dst);
        std::filesystem::remove(ndjson);

        const int dim = 16;
        const int n = 50;
        {
            logosdb::DB db(src, {.dim = dim});
            for (int i = 0; i < n; ++i)
            {
                auto v = unit_vec(dim, 30000 + i);
                db.put(
                    v, "row_" + std::to_string(i), "2025-02-01T00:00:" + std::to_string(i) + "Z");
            }
            db.export_ndjson(ndjson);
        }
        // The exported file should have exactly n non-empty lines.
        {
            std::ifstream f(ndjson);
            int lines = 0;
            std::string line;
            while (std::getline(f, line))
                if (!line.empty())
                    ++lines;
            CHECK(lines == n);
        }
        {
            logosdb::DB db(dst, {.dim = dim});
            db.import_ndjson(ndjson, /*chunk_size=*/8);
            CHECK(db.count() == (size_t)n);
            auto v = unit_vec(dim, 30000 + 25);
            auto hits = db.search(v, 1);
            REQUIRE(!hits.empty());
            CHECK(hits[0].id == 25u);
            CHECK(hits[0].text == "row_25");
        }

        std::filesystem::remove_all(src);
        std::filesystem::remove_all(dst);
        std::filesystem::remove(ndjson);
    }

    TEST_CASE("streaming: import resume from checkpoint after partial run")
    {
        std::string src = tmp_path("logosdb_test_stream_src2");
        std::string dst = tmp_path("logosdb_test_stream_dst2");
        std::string ndjson = tmp_path("logosdb_test_stream2.ndjson");
        std::string checkpoint = tmp_path("logosdb_test_stream2.checkpoint");
        std::filesystem::remove_all(src);
        std::filesystem::remove_all(dst);
        std::filesystem::remove(ndjson);
        std::filesystem::remove(checkpoint);

        const int dim = 8;
        const int n = 30;
        {
            logosdb::DB db(src, {.dim = dim});
            for (int i = 0; i < n; ++i)
            {
                auto v = unit_vec(dim, 40000 + i);
                db.put(v, "row_" + std::to_string(i));
            }
            db.export_ndjson(ndjson);
        }
        // Truncate the ndjson file so the first import sees half the rows and
        // writes a checkpoint at its byte offset.
        size_t total_size = std::filesystem::file_size(ndjson);
        std::string truncated = ndjson + ".half";
        {
            std::ifstream in(ndjson, std::ios::binary);
            std::ofstream out(truncated, std::ios::binary | std::ios::trunc);
            std::vector<char> buf(total_size);
            in.read(buf.data(), total_size);
            // Write only the first 10 NDJSON rows by line count.
            int written_lines = 0;
            size_t offset = 0;
            for (size_t i = 0; i < total_size; ++i)
            {
                if (buf[i] == '\n')
                {
                    ++written_lines;
                    if (written_lines == 10)
                    {
                        offset = i + 1;
                        break;
                    }
                }
            }
            out.write(buf.data(), static_cast<std::streamsize>(offset));
        }
        {
            logosdb::DB db(dst, {.dim = dim});
            db.import_ndjson(truncated, /*chunk_size=*/5, checkpoint, /*resume=*/false);
            CHECK(db.count() == 10u);
        }
        // Now resume against the full file: importer should skip past the
        // already-imported prefix using the checkpoint byte offset and only
        // ingest the remaining rows.
        {
            logosdb::DB db(dst, {.dim = dim});
            db.import_ndjson(ndjson, /*chunk_size=*/5, checkpoint, /*resume=*/true);
            CHECK(db.count() == (size_t)n);
        }

        std::filesystem::remove_all(src);
        std::filesystem::remove_all(dst);
        std::filesystem::remove(ndjson);
        std::filesystem::remove(truncated);
        std::filesystem::remove(checkpoint);
    }
}  // TEST_SUITE("streaming")

// ============================================================================
// Test Suite: Timestamp Range Search
// ============================================================================

TEST_SUITE("ts_range")
{
    TEST_CASE("ts_range: basic functionality")
    {
        std::string path = tmp_path("logosdb_test_ts_range");
        std::filesystem::remove_all(path);

        int dim = 64;
        logosdb::DB db(path, {.dim = dim});

        auto v0 = unit_vec(dim, 10000);
        auto v1 = unit_vec(dim, 10100);
        auto v2 = unit_vec(dim, 10200);
        auto v3 = unit_vec(dim, 10300);

        db.put(v0, "early morning", "2025-01-15T08:00:00Z");
        db.put(v1, "mid morning", "2025-01-15T10:00:00Z");
        db.put(v2, "afternoon", "2025-01-15T14:00:00Z");
        db.put(v3, "evening", "2025-01-15T20:00:00Z");

        auto hits = db.search_ts_range(v0, 5, "2025-01-15T09:00:00Z", "2025-01-15T15:00:00Z");
        CHECK(hits.size() == 2);

        bool found_v1 = false, found_v2 = false;
        for (auto& h : hits)
        {
            if (h.id == 1)
                found_v1 = true;
            if (h.id == 2)
                found_v2 = true;
        }
        CHECK(found_v1);
        CHECK(found_v2);

        hits = db.search_ts_range(v0, 5, "2025-01-15T14:00:00Z", "");
        CHECK(hits.size() == 2);

        hits = db.search_ts_range(v0, 4, "", "");
        CHECK(hits.size() == 4);

        std::filesystem::remove_all(path);
    }

    TEST_CASE("ts_range: edge cases and C API")
    {
        std::string path = tmp_path("logosdb_test_ts_range_edge");
        std::filesystem::remove_all(path);

        int dim = 32;
        logosdb::DB db(path, {.dim = dim});

        auto v0 = unit_vec(dim, 11000);
        auto v1 = unit_vec(dim, 11100);
        db.put(v0, "entry1", "2025-02-01T12:00:00Z");
        db.put(v1, "entry2", "2025-02-01T14:00:00Z");

        auto hits = db.search_ts_range(v0, 5, "2025-12-01T00:00:00Z", "2025-12-31T23:59:59Z");
        CHECK(hits.empty());

        auto v2 = unit_vec(dim, 11200);
        db.put(v2, "no timestamp", "");
        hits = db.search_ts_range(v0, 5, "", "");
        CHECK(hits.size() == 3);

        char* err = nullptr;
        logosdb_search_result_t* r = logosdb_search_ts_range(db.handle(),
                                                             v0.data(),
                                                             dim,
                                                             2,
                                                             "2025-02-01T00:00:00Z",
                                                             "2025-02-01T23:59:59Z",
                                                             10,
                                                             &err);
        CHECK(r != nullptr);
        CHECK(err == nullptr);
        if (r)
        {
            CHECK(logosdb_result_count(r) == 2);
            logosdb_result_free(r);
        }

        r = logosdb_search_ts_range(nullptr, v0.data(), dim, 1, nullptr, nullptr, 10, &err);
        CHECK(r == nullptr);
        CHECK(err != nullptr);
        free(err);
        err = nullptr;

        r = logosdb_search_ts_range(db.handle(), v0.data(), dim, 0, nullptr, nullptr, 10, &err);
        CHECK(r == nullptr);
        CHECK(err != nullptr);
        free(err);

        std::filesystem::remove_all(path);
    }

    TEST_CASE("ts_range: recall with alternating timestamps")
    {
        std::string path = tmp_path("logosdb_test_ts_range_recall");
        std::filesystem::remove_all(path);

        int dim = 64;
        int n = 100;
        logosdb::DB db(path, {.dim = dim, .max_elements = 200});

        std::vector<std::vector<float>> morning_vecs;
        std::vector<std::vector<float>> evening_vecs;

        for (int i = 0; i < n; ++i)
        {
            auto v = unit_vec(dim, 12000 + i);
            if (i % 2 == 0)
            {
                morning_vecs.push_back(v);
                db.put(v, "morning_" + std::to_string(i), "2025-03-01T09:00:00Z");
            }
            else
            {
                evening_vecs.push_back(v);
                db.put(v, "evening_" + std::to_string(i), "2025-03-01T18:00:00Z");
            }
        }

        auto query = morning_vecs[0];
        auto hits = db.search_ts_range(query, 10, "2025-03-01T00:00:00Z", "2025-03-01T12:00:00Z");

        bool all_morning = true;
        for (auto& h : hits)
        {
            if (h.id % 2 != 0)
            {
                all_morning = false;
                break;
            }
        }
        CHECK(all_morning);
        CHECK(hits.size() == 10);

        for (size_t i = 1; i < hits.size(); ++i)
        {
            CHECK(hits[i - 1].score >= hits[i].score);
        }

        std::filesystem::remove_all(path);
    }

}  // TEST_SUITE("ts_range")

// ============================================================================
// Test Suite: Distance Metrics
// ============================================================================

TEST_SUITE("distance")
{
    TEST_CASE("distance: cosine auto-normalization")
    {
        std::string path = tmp_path("logosdb_test_cosine");
        std::filesystem::remove_all(path);

        int dim = 64;
        logosdb::DB db(path, {.dim = dim, .distance = LOGOSDB_DIST_COSINE});

        auto v0 = unit_vec(dim, 13000);
        auto v1 = unit_vec(dim, 13100);

        for (int i = 0; i < dim; ++i)
        {
            v0[i] *= 5.0f;
            v1[i] *= 3.0f;
        }

        db.put(v0, "scaled v0");
        db.put(v1, "scaled v1");

        auto scaled_query = v0;
        auto hits = db.search(scaled_query, 2);

        CHECK(!hits.empty());
        CHECK(hits[0].id == 0);
        CHECK(hits[0].score > 0.99f);

        auto self_hits = db.search(scaled_query, 1);
        CHECK(!self_hits.empty());
        CHECK(self_hits[0].score > 0.99f);

        std::filesystem::remove_all(path);
    }

    TEST_CASE("distance: L2 (Euclidean)")
    {
        std::string path = tmp_path("logosdb_test_l2");
        std::filesystem::remove_all(path);

        int dim = 64;
        logosdb::DB db(path, {.dim = dim, .distance = LOGOSDB_DIST_L2});

        auto v0 = unit_vec(dim, 14000);
        auto v1 = unit_vec(dim, 14100);

        db.put(v0, "v0");
        db.put(v1, "v1");

        auto hits = db.search(v0, 2);

        CHECK(!hits.empty());
        CHECK(hits[0].id == 0);
        CHECK(hits[0].score > hits[1].score);

        std::filesystem::remove_all(path);
    }

    TEST_CASE("distance: persistence across reopen")
    {
        std::string path = tmp_path("logosdb_test_dist_persist");
        std::filesystem::remove_all(path);

        int dim = 32;

        {
            logosdb::DB db(path, {.dim = dim, .distance = LOGOSDB_DIST_COSINE});
            auto v = unit_vec(dim, 15000);
            db.put(v, "test");
        }

        {
            logosdb::DB db(path, {.dim = dim, .distance = LOGOSDB_DIST_COSINE});
            auto v = unit_vec(dim, 15000);
            auto hits = db.search(v, 1);
            CHECK(!hits.empty());
            CHECK(hits[0].id == 0);
        }

        std::filesystem::remove_all(path);
    }

    TEST_CASE("distance: mismatch error")
    {
        std::string path = tmp_path("logosdb_test_dist_mismatch");
        std::filesystem::remove_all(path);

        int dim = 32;

        {
            logosdb::DB db(path, {.dim = dim, .distance = LOGOSDB_DIST_COSINE});
            auto v = unit_vec(dim, 16000);
            db.put(v, "test");
        }

        bool caught = false;
        try
        {
            logosdb::DB db(path, {.dim = dim, .distance = LOGOSDB_DIST_L2});
        }
        catch (const std::runtime_error& e)
        {
            caught = true;
            CHECK(std::string(e.what()).find("distance metric mismatch") != std::string::npos);
        }
        CHECK(caught);

        logosdb_options_t* opts = logosdb_options_create();
        CHECK(logosdb_options_set_distance(opts, LOGOSDB_DIST_IP) == 0);
        CHECK(logosdb_options_set_distance(opts, LOGOSDB_DIST_COSINE) == 0);
        CHECK(logosdb_options_set_distance(opts, LOGOSDB_DIST_L2) == 0);
        CHECK(logosdb_options_set_distance(opts, 99) == -1);
        CHECK(logosdb_options_set_distance(nullptr, LOGOSDB_DIST_IP) == -1);
        logosdb_options_destroy(opts);

        std::filesystem::remove_all(path);
    }

}  // TEST_SUITE("distance")

// ============================================================================
// Test Suite: CLI
// ============================================================================

TEST_SUITE("cli")
{
    TEST_CASE("cli: info reads dim from header")
    {
        std::string path = tmp_path("logosdb_test_cli_info");
        std::filesystem::remove_all(path);

        logosdb::DB db(path, {.dim = 64});
        auto v = unit_vec(64, 17000);
        db.put(v, "test entry", "2025-01-01T00:00:00Z");

        std::string output;
        int rc = run_cli("info " + path, output);
        CHECK(rc == 0);
        CHECK(output.find("dim        : 64") != std::string::npos);
        CHECK(output.find("count      : 1") != std::string::npos);

        output.clear();
        rc = run_cli("info " + path + " --json", output);
        CHECK(rc == 0);
        CHECK(output.find("\"dim\": 64") != std::string::npos);
        CHECK(output.find("\"count\": 1") != std::string::npos);

        std::filesystem::remove_all(path);
    }

    TEST_CASE("cli: export/import roundtrip")
    {
        std::string path = tmp_path("logosdb_test_cli_export");
        std::string import_path = tmp_path("logosdb_test_cli_import");
        std::string export_file = tmp_path("test_export.jsonl");
        std::filesystem::remove_all(path);
        std::filesystem::remove_all(import_path);
        std::remove(export_file.c_str());

        logosdb::DB db(path, {.dim = 32});
        auto v0 = unit_vec(32, 18000);
        auto v1 = unit_vec(32, 18100);
        db.put(v0, "first", "2025-01-10T00:00:00Z");
        db.put(v1, "second", "2025-01-11T00:00:00Z");

        std::string output;
        int rc = run_cli("export " + path + " --output " + export_file, output);
        CHECK(rc == 0);
        CHECK(output.find("Exported rows to") != std::string::npos);

        std::ifstream check(export_file);
        CHECK(check.good());
        check.close();

        rc = run_cli("import " + import_path + " --dim 32 --input " + export_file, output);
        CHECK(rc == 0);
        CHECK(output.find("Imported 2 rows") != std::string::npos);

        logosdb::DB import_db(import_path, {.dim = 32});
        CHECK(import_db.count() == 2);

        std::filesystem::remove_all(path);
        std::filesystem::remove_all(import_path);
        std::remove(export_file.c_str());
    }

    TEST_CASE("cli: search with timestamp range")
    {
        std::string path = tmp_path("logosdb_test_cli_ts");
        std::filesystem::remove_all(path);

        logosdb::DB db(path, {.dim = 32});
        auto v0 = unit_vec(32, 19000);
        auto v1 = unit_vec(32, 19100);
        db.put(v0, "early", "2025-01-10T08:00:00Z");
        db.put(v1, "late", "2025-01-15T18:00:00Z");

        {
            std::ofstream qf(tmp_path("query_vec.bin"), std::ios::binary);
            qf.write(reinterpret_cast<const char*>(v0.data()), 32 * sizeof(float));
            qf.close();
        }

        std::string output;
        int rc = run_cli("search " + path + " --query-file " + tmp_path("query_vec.bin") +
                             " --top-k 10 --json",
                         output);
        CHECK(rc == 0);
        int results = 0;
        size_t pos = 0;
        while ((pos = output.find("\"rank\":", pos)) != std::string::npos)
        {
            results++;
            pos++;
        }
        CHECK(results == 2);

        output.clear();
        rc = run_cli("search " + path + " --query-file " + tmp_path("query_vec.bin") +
                         " --ts-from 2025-01-01T00:00:00Z --ts-to "
                         "2025-01-12T00:00:00Z --top-k 10 --json",
                     output);
        CHECK(rc == 0);
        CHECK(output.find("early") != std::string::npos);
        CHECK(output.find("late") == std::string::npos);

        std::filesystem::remove_all(path);
        std::remove(tmp_path("query_vec.bin").c_str());
    }

    TEST_CASE("cli: doctor reports healthy database")
    {
        std::string path = tmp_path("logosdb_test_cli_doctor");
        std::filesystem::remove_all(path);

        logosdb::DB db(path, {.dim = 32});
        db.put(unit_vec(32, 42000), "x", "2025-01-01T00:00:00Z");

        std::string output;
        int rc = run_cli("doctor " + path, output);
        CHECK(rc == 0);
        CHECK(output.find("probe logosdb_open") != std::string::npos);
        CHECK(output.find("vectors layout      : OK") != std::string::npos);

        output.clear();
        rc = run_cli("doctor " + path + " --json", output);
        CHECK(rc == 0);
        CHECK(output.find("\"library_version\":") != std::string::npos);
        CHECK(output.find(LOGOSDB_VERSION_STRING) != std::string::npos);
        CHECK(output.find("\"layout_ok\": true") != std::string::npos);

        std::filesystem::remove_all(path);
    }

    TEST_CASE("cli: upgrade dry-run and apply on legacy vectors header")
    {
        std::string path = tmp_path("logosdb_test_cli_upgrade_hdr");
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
        const std::string vec = path + "/vectors.bin";

        {
            std::ofstream out(vec, std::ios::binary);
            uint32_t hdr32[4] = {0x4C4F474FU, 1u, 4u, 0u};
            uint64_t n_rows = 1ull;
            uint64_t reserved2 = 0ull;
            out.write(reinterpret_cast<const char*>(hdr32), sizeof(hdr32));
            out.write(reinterpret_cast<const char*>(&n_rows), sizeof(n_rows));
            out.write(reinterpret_cast<const char*>(&reserved2), sizeof(reserved2));
            float row[4] = {0.25f, 0.25f, 0.25f, 0.25f};
            out.write(reinterpret_cast<const char*>(row), sizeof(row));
        }

        std::string o;
        CHECK(run_cli("upgrade " + path, o) == 0);
        CHECK(o.find("dry run") != std::string::npos);

        o.clear();
        CHECK(run_cli("upgrade " + path + " --apply", o) == 0);
        CHECK(o.find("Wrote storage header v2") != std::string::npos);

        std::ifstream in(vec, std::ios::binary);
        uint32_t ver = 0;
        in.seekg(4);
        in.read(reinterpret_cast<char*>(&ver), sizeof(ver));
        CHECK(ver == 2u);

        o.clear();
        CHECK(run_cli("upgrade " + path, o) == 0);
        CHECK(o.find("already storage format v2") != std::string::npos);

        std::filesystem::remove_all(path);
    }

    TEST_CASE("cli: snapshot and restore roundtrip")
    {
        std::string src = tmp_path("logosdb_test_snap_src");
        std::string snap = tmp_path("logosdb_test_snap_out");
        std::string dst = tmp_path("logosdb_test_snap_dst");
        std::filesystem::remove_all(src);
        std::filesystem::remove_all(snap);
        std::filesystem::remove_all(dst);

        {
            logosdb::DB db(src, {.dim = 32});
            db.put(unit_vec(32, 50111), "hello", "2025-01-01T00:00:00Z");
            db.put(unit_vec(32, 50222), "world", "2025-02-01T00:00:00Z");
        }

        std::string output;
        CHECK(run_cli("snapshot " + src + " " + snap + " --overwrite", output) == 0);
        CHECK(output.find("snapshot written") != std::string::npos);
        CHECK(std::filesystem::exists(snap + "/snapshot.json"));

        output.clear();
        CHECK(run_cli("restore " + snap + " " + dst + " --force", output) == 0);
        CHECK(output.find("restored snapshot") != std::string::npos);

        {
            logosdb::DB db(dst, {.dim = 32});
            CHECK(db.count() == 2);
            auto hits = db.search(unit_vec(32, 50111), 1);
            CHECK(!hits.empty());
            CHECK(hits[0].text == "hello");
        }

        std::filesystem::remove_all(src);
        std::filesystem::remove_all(snap);
        std::filesystem::remove_all(dst);
    }

    TEST_CASE("cli: restore rejects missing manifest")
    {
        std::string snap = tmp_path("logosdb_test_restore_bad");
        std::string dst = tmp_path("logosdb_test_restore_dst");
        std::filesystem::remove_all(snap);
        std::filesystem::remove_all(dst);
        std::filesystem::create_directories(snap);
        std::string o;
        CHECK(run_cli("restore " + snap + " " + dst + " --force", o) != 0);
        std::filesystem::remove_all(snap);
    }

    TEST_CASE("cli: stats and compact")
    {
        std::string src = tmp_path("logosdb_test_cli_stats_src");
        std::string dst = tmp_path("logosdb_test_cli_stats_dst");
        std::filesystem::remove_all(src);
        std::filesystem::remove_all(dst);

        {
            logosdb::DB db(src, {.dim = 16});
            db.put(unit_vec(16, 88001), "a");
            db.put(unit_vec(16, 88002), "b");
            db.del(0);
            auto hits = db.search(unit_vec(16, 88002), 1);
            CHECK(!hits.empty());
        }

        std::string o;
        CHECK(run_cli("stats " + src, o) == 0);
        CHECK(o.find("put ok / fail") != std::string::npos);
        CHECK(o.find("search ok / fail") != std::string::npos);

        o.clear();
        CHECK(run_cli("compact " + src + " " + dst + " --force", o) == 0);
        CHECK(o.find("compact completed") != std::string::npos);

        {
            logosdb::DB db2(dst, {.dim = 16});
            CHECK(db2.count() == 1);
            CHECK(db2.count_live() == 1);
            auto h = db2.search(unit_vec(16, 88002), 1);
            CHECK(!h.empty());
            CHECK(h[0].text == "b");
        }

        std::filesystem::remove_all(src);
        std::filesystem::remove_all(dst);
    }

}  // TEST_SUITE("cli")

// ============================================================================
// Test Suite: Storage (reduced precision)
// ============================================================================

TEST_SUITE("storage")
{
    TEST_CASE("storage: float16 basic")
    {
        std::string path = tmp_path("logosdb_test_float16");
        std::filesystem::remove_all(path);

        int dim = 64;
        logosdb::DB db(path, {.dim = dim, .dtype = LOGOSDB_DTYPE_FLOAT16});

        auto v0 = unit_vec(dim, 8000);
        auto v1 = unit_vec(dim, 8100);
        auto v2 = unit_vec(dim, 8200);

        db.put(v0, "first", "2025-01-01T00:00:00Z");
        db.put(v1, "second", "2025-01-02T00:00:00Z");
        db.put(v2, "third", "2025-01-03T00:00:00Z");

        CHECK(db.count() == 3);

        auto hits = db.search(v0, 3);
        CHECK(!hits.empty());
        CHECK(hits[0].id == 0);
        CHECK(hits[0].score > 0.99f);

        {
            logosdb::DB db2(path, {.dim = dim, .dtype = LOGOSDB_DTYPE_FLOAT16});
            CHECK(db2.count() == 3);

            auto hits2 = db2.search(v1, 3);
            CHECK(!hits2.empty());
            CHECK(hits2[0].id == 1);
        }

        size_t n_rows = 0;
        int d = 0;
        auto raw = db.raw_vectors(n_rows, d);
        CHECK(!raw.empty());
        CHECK(n_rows == 3);
        CHECK(d == dim);
        float diff = 0.0f;
        for (int i = 0; i < dim; ++i)
            diff += std::fabs(raw[i] - v0[i]);
        CHECK(diff < 0.05f);

        std::filesystem::remove_all(path);
    }

    TEST_CASE("storage: int8 basic")
    {
        std::string path = tmp_path("logosdb_test_int8");
        std::filesystem::remove_all(path);

        int dim = 64;
        logosdb::DB db(path, {.dim = dim, .dtype = LOGOSDB_DTYPE_INT8});

        auto v0 = unit_vec(dim, 9000);
        auto v1 = unit_vec(dim, 9100);
        auto v2 = unit_vec(dim, 9200);

        db.put(v0, "first", "2025-01-01T00:00:00Z");
        db.put(v1, "second", "2025-01-02T00:00:00Z");
        db.put(v2, "third", "2025-01-03T00:00:00Z");

        CHECK(db.count() == 3);

        auto hits = db.search(v0, 3);
        CHECK(!hits.empty());
        CHECK(hits[0].id == 0);
        CHECK(hits[0].score > 0.90f);

        {
            logosdb::DB db2(path, {.dim = dim, .dtype = LOGOSDB_DTYPE_INT8});
            CHECK(db2.count() == 3);

            auto hits2 = db2.search(v1, 3);
            CHECK(!hits2.empty());
            CHECK(hits2[0].id == 1);
        }

        size_t n_rows = 0;
        int d = 0;
        auto raw = db.raw_vectors(n_rows, d);
        CHECK(!raw.empty());
        CHECK(n_rows == 3);
        CHECK(d == dim);
        float diff = 0.0f;
        for (int i = 0; i < dim; ++i)
            diff += std::fabs(raw[i] - v0[i]);
        CHECK(diff < 0.15f);

        std::filesystem::remove_all(path);
    }

    TEST_CASE("storage: dtype mismatch on reopen")
    {
        std::string path = tmp_path("logosdb_test_dtype_mismatch");
        std::filesystem::remove_all(path);

        int dim = 32;

        {
            logosdb::DB db(path, {.dim = dim, .dtype = LOGOSDB_DTYPE_FLOAT16});
            auto v = unit_vec(dim, 10000);
            db.put(v, "test");
        }

        CHECK_THROWS_AS(logosdb::DB(path, {.dim = dim, .dtype = LOGOSDB_DTYPE_FLOAT32}),
                        std::runtime_error);

        std::filesystem::remove_all(path);
    }

}  // TEST_SUITE("storage")

// ============================================================================
// Test Suite: Producer tag (Neuralese)
// ============================================================================

TEST_SUITE("producer")
{
    static logosdb::Producer tag4096()
    {
        logosdb::Producer p;
        p.model_id = "org/model";
        p.point = "layer.24";
        p.dim = 4096;
        p.dtype = LOGOSDB_DTYPE_FLOAT16;
        return p;
    }

    TEST_CASE("producer: round-trip null text")
    {
        std::string path = tmp_path("logosdb_test_producer_rt");
        std::filesystem::remove_all(path);
        const int dim = 128;
        logosdb::Options o{};
        o.dim = dim;
        o.max_elements = 16;
        o.has_producer = true;
        o.producer = {"m1", "p1", dim, LOGOSDB_DTYPE_FLOAT32};
        {
            logosdb::DB db(path, o);
            auto v = unit_vec(dim, 12001);
            db.put(v, {});
            auto hits = db.search(v, 1);
            REQUIRE(!hits.empty());
            CHECK(hits[0].text.empty());
            auto row = db.get(0);
            CHECK(row.text.empty());
        }

        logosdb::DB db2(path, o);
        auto got = db2.producer();
        REQUIRE(got.has_value());
        CHECK(got->model_id == "m1");
        CHECK(got->point == "p1");
        CHECK(got->dim == dim);
        db2.put(unit_vec(dim, 12002), {});
        std::filesystem::remove_all(path);
    }

    TEST_CASE("producer: reopen without option loads tag")
    {
        std::string path = tmp_path("logosdb_test_producer_load");
        std::filesystem::remove_all(path);
        const int dim = 64;
        {
            logosdb::Options o{};
            o.dim = dim;
            o.has_producer = true;
            o.producer = {"m2", "p2", dim, LOGOSDB_DTYPE_FLOAT32};
            logosdb::DB db(path, o);
            db.put(unit_vec(dim, 13001), "x");
        }
        logosdb::DB db2(path, {.dim = dim});
        CHECK(db2.producer().has_value());
        db2.put(unit_vec(dim, 13002), {});
        std::filesystem::remove_all(path);
    }

    TEST_CASE("producer: mismatch model_id")
    {
        std::string path = tmp_path("logosdb_test_producer_mismatch");
        std::filesystem::remove_all(path);
        const int dim = 32;
        logosdb::Options o{};
        o.dim = dim;
        o.has_producer = true;
        o.producer = {"a", "b", dim, LOGOSDB_DTYPE_FLOAT32};
        {
            logosdb::DB db(path, o);
            db.put(unit_vec(dim, 14001), {});
        }
        logosdb::Options bad = o;
        bad.producer.model_id = "other";
        CHECK_THROWS_AS(logosdb::DB(path, bad), std::runtime_error);
        std::filesystem::remove_all(path);
    }

    TEST_CASE("producer: existing db without tag rejects new producer")
    {
        std::string path = tmp_path("logosdb_test_producer_no_tag");
        std::filesystem::remove_all(path);
        const int dim = 32;
        {
            logosdb::DB db(path, {.dim = dim});
            db.put(unit_vec(dim, 15001), "t");
        }
        logosdb::Options o{};
        o.dim = dim;
        o.has_producer = true;
        o.producer = {"m", "p", dim, LOGOSDB_DTYPE_FLOAT32};
        try
        {
            logosdb::DB(path, o);
            CHECK(false);
        }
        catch (const std::runtime_error& e)
        {
            CHECK(std::string(e.what()).find("database has no producer tag") != std::string::npos);
        }
        CHECK(!std::filesystem::exists(path + "/producer.json"));
        std::filesystem::remove_all(path);
    }

    TEST_CASE("producer: wide dims 4096 and 8192")
    {
        for (int dim : {4096, 8192})
        {
            std::string path = tmp_path("logosdb_test_producer_wide_" + std::to_string(dim));
            std::filesystem::remove_all(path);
            logosdb::DB db(path, {.dim = dim, .max_elements = 16});
            auto v = unit_vec(dim, 16000 + dim);
            db.put(v, {});
            auto hits = db.search(v, 1);
            REQUIRE(!hits.empty());
            CHECK(hits[0].id == 0);
            db.get(0);
            logosdb::DB db2(path, {.dim = dim, .max_elements = 16});
            CHECK(db2.count() == 1);
            std::filesystem::remove_all(path);
        }
    }

    TEST_CASE("producer: fp16 dim 4096 recall id")
    {
        std::string path = tmp_path("logosdb_test_producer_fp16");
        std::filesystem::remove_all(path);
        const int dim = 4096;
        logosdb::Options o{};
        o.dim = dim;
        o.dtype = LOGOSDB_DTYPE_FLOAT16;
        o.max_elements = 16;
        o.has_producer = true;
        o.producer = tag4096();
        logosdb::DB db(path, o);
        auto v = unit_vec(dim, 17000);
        db.put(v, {});
        auto row = db.get(0);
        float rel = 0.0f;
        for (int i = 0; i < dim; ++i)
            rel += std::fabs(row.embedding[static_cast<size_t>(i)] - v[static_cast<size_t>(i)]) /
                   (std::fabs(v[static_cast<size_t>(i)]) + 1e-6f);
        rel /= static_cast<float>(dim);
        CHECK(rel < 1e-3f);
        auto hits = db.search(v, 1);
        REQUIRE(!hits.empty());
        CHECK(hits[0].id == 0);
        std::filesystem::remove_all(path);
    }

    TEST_CASE("producer: compact copies tag")
    {
        std::string src = tmp_path("logosdb_test_producer_compact_src");
        std::string dst = tmp_path("logosdb_test_producer_compact_dst");
        std::filesystem::remove_all(src);
        std::filesystem::remove_all(dst);
        const int dim = 64;
        logosdb::Options o{};
        o.dim = dim;
        o.has_producer = true;
        o.producer = {"cm", "cp", dim, LOGOSDB_DTYPE_FLOAT32};
        {
            logosdb::DB db(src, o);
            db.put(unit_vec(dim, 18001), "hi");
        }
        logosdb::compact(src, dst);
        CHECK(std::filesystem::exists(dst + "/producer.json"));
        logosdb::DB out(dst, {.dim = dim});
        auto p = out.producer();
        REQUIRE(p.has_value());
        CHECK(p->model_id == "cm");
        std::filesystem::remove_all(src);
        std::filesystem::remove_all(dst);
    }

    TEST_CASE("producer: untagged compact has no sidecar")
    {
        std::string src = tmp_path("logosdb_test_producer_compact_plain_src");
        std::string dst = tmp_path("logosdb_test_producer_compact_plain_dst");
        std::filesystem::remove_all(src);
        std::filesystem::remove_all(dst);
        const int dim = 32;
        {
            logosdb::DB db(src, {.dim = dim});
            db.put(unit_vec(dim, 19001), "t");
        }
        logosdb::compact(src, dst);
        CHECK(!std::filesystem::exists(dst + "/producer.json"));
        std::filesystem::remove_all(src);
        std::filesystem::remove_all(dst);
    }

    TEST_CASE("producer: truncated json fails open")
    {
        std::string path = tmp_path("logosdb_test_producer_bad_json");
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
        {
            std::ofstream f(path + "/producer.json");
            f << "{\"v\":1,\"model_id\":\"m\"";
        }
        CHECK_THROWS_AS(logosdb::DB(path, {.dim = 32}), std::runtime_error);
        std::filesystem::remove_all(path);
    }

}  // TEST_SUITE("producer")

TEST_SUITE("storage")
{
    TEST_CASE("storage: pointers stable across appends")
    {
        std::string path = tmp_path("logosdb_test_stable_pointers");
        std::filesystem::remove_all(path);

        int dim = 32;
        logosdb::DB db(path, {.dim = dim});

        auto v0 = unit_vec(dim, 20000);
        db.put(v0, "first", "2025-01-01T00:00:00Z");

        size_t n_rows = 0;
        int d = 0;
        auto raw = db.raw_vectors(n_rows, d);
        CHECK(!raw.empty());
        CHECK(n_rows == 1);

        float diff = 0.0f;
        for (int i = 0; i < dim; ++i)
            diff += std::fabs(raw[i] - v0[i]);
        CHECK(diff < 1e-5f);

        for (int i = 0; i < 100; ++i)
        {
            auto v = unit_vec(dim, 20001 + i);
            db.put(v, "batch", "2025-01-01T00:00:00Z");
        }

        raw = db.raw_vectors(n_rows, d);
        CHECK(n_rows == 101);

        diff = 0.0f;
        for (int i = 0; i < dim; ++i)
            diff += std::fabs(raw[i] - v0[i]);
        CHECK(diff < 1e-5f);

        auto hits = db.search(v0, 1);
        CHECK(!hits.empty());
        CHECK(hits[0].id == 0);

        std::filesystem::remove_all(path);
    }

}  // TEST_SUITE("storage")

// ============================================================================
// Test Suite: L2 Normalization
// ============================================================================

TEST_SUITE("l2_normalize")
{
    TEST_CASE("l2_normalize: basic random vectors")
    {
        std::mt19937 rng(12345);
        std::normal_distribution<float> dist(0.0f, 1.0f);

        int dim = 128;
        std::vector<float> vec(dim);
        for (int i = 0; i < dim; ++i)
            vec[i] = dist(rng);

        float orig_norm_sq = 0.0f;
        for (float v : vec)
            orig_norm_sq += v * v;
        float orig_norm = std::sqrt(orig_norm_sq);
        CHECK(orig_norm > 5.0f);

        int rc = logosdb_l2_normalize(vec.data(), dim);
        CHECK(rc == 0);

        float norm_sq = 0.0f;
        for (float v : vec)
            norm_sq += v * v;
        float norm = std::sqrt(norm_sq);
        CHECK(std::abs(norm - 1.0f) < 1e-5f);

        std::vector<float> v2(dim);
        for (int i = 0; i < dim; ++i)
            v2[i] = 3.0f * dist(rng);

        rc = logosdb_l2_normalize(v2.data(), dim);
        CHECK(rc == 0);

        norm_sq = 0.0f;
        for (float v : v2)
            norm_sq += v * v;
        norm = std::sqrt(norm_sq);
        CHECK(std::abs(norm - 1.0f) < 1e-5f);
    }

    TEST_CASE("l2_normalize: already normalized stays unit")
    {
        int dim = 64;
        auto v = unit_vec(dim, 50000);

        float norm_sq = 0.0f;
        for (float val : v)
            norm_sq += val * val;
        CHECK(std::abs(std::sqrt(norm_sq) - 1.0f) < 1e-5f);

        int rc = logosdb_l2_normalize(v.data(), dim);
        CHECK(rc == 0);

        norm_sq = 0.0f;
        for (float val : v)
            norm_sq += val * val;
        float norm = std::sqrt(norm_sq);
        CHECK(std::abs(norm - 1.0f) < 1e-5f);
    }

    TEST_CASE("l2_normalize: zero vector returns error")
    {
        int dim = 32;
        std::vector<float> zero_vec(dim, 0.0f);

        int rc = logosdb_l2_normalize(zero_vec.data(), dim);
        CHECK(rc == -1);

        for (float v : zero_vec)
            CHECK(v == 0.0f);
    }

    TEST_CASE("l2_normalize: very small values")
    {
        int dim = 128;
        std::vector<float> small_vec(dim);
        for (int i = 0; i < dim; ++i)
            small_vec[i] = 1e-20f;

        int rc = logosdb_l2_normalize(small_vec.data(), dim);
        CHECK(rc == 0);

        float norm_sq = 0.0f;
        for (float v : small_vec)
            norm_sq += v * v;
        float norm = std::sqrt(norm_sq);
        CHECK(std::abs(norm - 1.0f) < 1e-5f);
    }

    TEST_CASE("l2_normalize: C++ wrappers")
    {
        int dim = 64;
        std::mt19937 rng(60000);
        std::normal_distribution<float> dist(0.0f, 1.0f);

        std::vector<float> v1(dim);
        for (int i = 0; i < dim; ++i)
            v1[i] = 5.0f * dist(rng);

        bool ok = logosdb::l2_normalize(v1);
        CHECK(ok);

        float norm_sq = 0.0f;
        for (float v : v1)
            norm_sq += v * v;
        CHECK(std::abs(std::sqrt(norm_sq) - 1.0f) < 1e-5f);

        std::vector<float> v2(dim);
        for (int i = 0; i < dim; ++i)
            v2[i] = 3.0f * dist(rng);
        std::vector<float> v2_orig = v2;

        std::vector<float> v2_normed = logosdb::l2_normalized(v2);

        for (int i = 0; i < dim; ++i)
            CHECK(v2[i] == v2_orig[i]);

        norm_sq = 0.0f;
        for (float v : v2_normed)
            norm_sq += v * v;
        CHECK(std::abs(std::sqrt(norm_sq) - 1.0f) < 1e-5f);

        std::vector<float> zero_vec(dim, 0.0f);
        ok = logosdb::l2_normalize(zero_vec);
        CHECK(!ok);
    }

}  // TEST_SUITE("l2_normalize")

// ============================================================================
// Test Suite: Scoring
// ============================================================================

TEST_SUITE("scoring")
{
    TEST_CASE("scoring: self-similarity is ~1.0")
    {
        std::string path = tmp_path("logosdb_test_selfscore");
        std::filesystem::remove_all(path);

        int dim = 64;
        logosdb::DB db(path, {.dim = dim});
        auto v = unit_vec(dim, 1500);
        db.put(v, "self");

        auto hits = db.search(v, 1);
        CHECK(!hits.empty());
        CHECK(hits[0].score > 0.99f);

        std::filesystem::remove_all(path);
    }

}  // TEST_SUITE("scoring")

TEST_SUITE("search_primitives")
{
    static logosdb_id_filter_t make_filter()
    {
        logosdb_id_filter_t f;
        logosdb_id_filter_init(&f);
        return f;
    }

    TEST_CASE("search_filtered: deny-only drops nearest")
    {
        std::string path = tmp_path("logosdb_test_deny");
        std::filesystem::remove_all(path);
        const int dim = 16;
        logosdb::DB db(path, {.dim = dim, .ef_search = 50});
        auto q = unit_vec(dim, 7001);
        auto near = unit_vec(dim, 7002);
        auto far = unit_vec(dim, 7003);
        uint64_t id_near = db.put(near, "near");
        db.put(far, "far");

        logosdb_id_filter_t f = make_filter();
        uint64_t deny[] = {id_near};
        f.deny = deny;
        f.n_deny = 1;

        auto hits = db.search_filtered(q, 5, f);
        CHECK(hits.size() >= 1);
        for (auto& h : hits)
            CHECK(h.id != id_near);

        std::filesystem::remove_all(path);
    }

    TEST_CASE("set_ef_search: runtime update and stats")
    {
        std::string path = tmp_path("logosdb_test_set_ef");
        std::filesystem::remove_all(path);
        logosdb::DB db(path, {.dim = 4, .ef_search = 64});
        db.put(unit_vec(4, 7050));
        db.set_ef_search(128);
        auto s = db.get_stats();
        CHECK(s.ef_search == 128);
        std::filesystem::remove_all(path);
    }

    TEST_CASE("open rejects ef_search above LOGOSDB_EF_SEARCH_MAX")
    {
        std::string path = tmp_path("logosdb_test_ef_open");
        std::filesystem::remove_all(path);
        const int dim = 4;

        {
            char* err = nullptr;
            logosdb_options_t* o = logosdb_options_create();
            logosdb_options_set_dim(o, dim);
            logosdb_options_set_ef_search(o, 4096);
            logosdb_t* db = logosdb_open(path.c_str(), o, &err);
            logosdb_options_destroy(o);
            REQUIRE(db != nullptr);
            logosdb_stats_t st{};
            logosdb_stats(db, &st);
            CHECK(st.ef_search == 4096);
            logosdb_close(db);
            std::filesystem::remove_all(path);
        }

        for (int bad : {4097, INT_MAX})
        {
            std::filesystem::remove_all(path);
            char* err = nullptr;
            logosdb_options_t* o = logosdb_options_create();
            logosdb_options_set_dim(o, dim);
            logosdb_options_set_ef_search(o, bad);
            logosdb_t* db = logosdb_open(path.c_str(), o, &err);
            logosdb_options_destroy(o);
            CHECK(db == nullptr);
            REQUIRE(err != nullptr);
            CHECK(std::string(err).find("4096") != std::string::npos);
            free(err);
            CHECK(!std::filesystem::exists(path));
        }

        {
            std::filesystem::remove_all(path);
            char* err = nullptr;
            logosdb_options_t* o = logosdb_options_create();
            logosdb_options_set_dim(o, dim);
            logosdb_options_set_ef_search(o, 0);
            logosdb_t* db = logosdb_open(path.c_str(), o, &err);
            logosdb_options_destroy(o);
            REQUIRE(db != nullptr);
            logosdb_stats_t st{};
            logosdb_stats(db, &st);
            CHECK(st.ef_search == 1600);
            auto v = unit_vec(dim, 99001);
            logosdb_search_result_t* sr = logosdb_search(db, v.data(), dim, 4097, &err);
            CHECK(sr != nullptr);
            logosdb_result_free(sr);
            logosdb_close(db);
            std::filesystem::remove_all(path);
        }
    }

    TEST_CASE("search_ts_range rejects candidate_k 100001")
    {
        std::string path = tmp_path("logosdb_test_ck_cap");
        std::filesystem::remove_all(path);
        const int dim = 4;
        logosdb::DB db(path, {.dim = dim});
        auto v = unit_vec(dim, 99002);
        db.put(v, "x", "2020-01-01T00:00:00Z");
        auto q = v;
        char* err = nullptr;
        logosdb_search_result_t* bad = logosdb_search_ts_range_ex(
            db.handle(), q.data(), dim, 3, nullptr, nullptr, 100001, 0, &err);
        CHECK(bad == nullptr);
        REQUIRE(err != nullptr);
        CHECK(std::string(err).find("LOGOSDB_CANDIDATE_K_MAX") != std::string::npos);
        free(err);
        logosdb_stats_t st{};
        logosdb_stats(db.handle(), &st);
        CHECK(st.search_ts_failed >= 1);
        CHECK(st.search_ts_success == 0);

        err = nullptr;
        logosdb_search_result_t* ok_ck = logosdb_search_ts_range_ex(
            db.handle(), q.data(), dim, 3, nullptr, nullptr, 100000, 0, &err);
        CHECK(ok_ck != nullptr);
        logosdb_result_free(ok_ck);

        err = nullptr;
        logosdb_search_result_t* def_ck =
            logosdb_search_ts_range_ex(db.handle(), q.data(), dim, 3, nullptr, nullptr, 0, 0, &err);
        CHECK(def_ck != nullptr);
        logosdb_result_free(def_ck);

        err = nullptr;
        logosdb_search_result_t* big_top = logosdb_search(db.handle(), q.data(), dim, 5000, &err);
        CHECK(big_top != nullptr);
        logosdb_result_free(big_top);

        std::filesystem::remove_all(path);
    }

    TEST_CASE("max_text rejects oversize and accepts at limit")
    {
        std::string path = tmp_path("logosdb_test_max_text");
        std::filesystem::remove_all(path);
        const int dim = 4;
        constexpr size_t kMax = 8;
        char* err = nullptr;
        logosdb_options_t* o = logosdb_options_create();
        logosdb_options_set_dim(o, dim);
        logosdb_options_set_max_text(o, kMax);
        logosdb_t* db = logosdb_open(path.c_str(), o, &err);
        logosdb_options_destroy(o);
        REQUIRE(db != nullptr);

        auto v = unit_vec(dim, 88001);
        std::string at_limit(kMax, 'a');
        std::string too_long(kMax + 1, 'b');

        uint64_t ok_id = logosdb_put(db, v.data(), dim, at_limit.c_str(), nullptr, &err);
        REQUIRE(ok_id != UINT64_MAX);

        uint64_t bad_id = logosdb_put(db, v.data(), dim, too_long.c_str(), nullptr, &err);
        CHECK(bad_id == UINT64_MAX);
        REQUIRE(err != nullptr);
        CHECK(std::string(err).find("max_text") != std::string::npos);
        free(err);
        err = nullptr;

        CHECK(logosdb_count(db) == 1);

        logosdb_close(db);
        std::filesystem::remove_all(path);
    }

    TEST_CASE("default open: two processes can open the same directory")
    {
        std::string path = tmp_path("logosdb_test_dual_open");
        std::filesystem::remove_all(path);
        const int dim = 4;

        pid_t child = fork();
        REQUIRE(child >= 0);

        if (child == 0)
        {
            char* err = nullptr;
            logosdb_options_t* o = logosdb_options_create();
            logosdb_options_set_dim(o, dim);
            logosdb_t* db = logosdb_open(path.c_str(), o, &err);
            logosdb_options_destroy(o);
            if (!db)
            {
                if (err)
                    free(err);
                _exit(1);
            }
            logosdb_close(db);
            _exit(0);
        }

        int status = 0;
        REQUIRE(waitpid(child, &status, 0) == child);
        CHECK(WIFEXITED(status));
        CHECK(WEXITSTATUS(status) == 0);

        char* err = nullptr;
        logosdb_options_t* o = logosdb_options_create();
        logosdb_options_set_dim(o, dim);
        logosdb_t* parent_db = logosdb_open(path.c_str(), o, &err);
        logosdb_options_destroy(o);
        REQUIRE(parent_db != nullptr);

        logosdb_close(parent_db);
        std::filesystem::remove_all(path);
    }

    TEST_CASE("exclusive open: second process fails")
    {
        std::string path = tmp_path("logosdb_test_exclusive");
        std::filesystem::remove_all(path);
        const int dim = 4;

        char* err = nullptr;
        logosdb_options_t* o = logosdb_options_create();
        logosdb_options_set_dim(o, dim);
        logosdb_options_set_exclusive(o, 1);
        logosdb_t* parent_db = logosdb_open(path.c_str(), o, &err);
        logosdb_options_destroy(o);
        REQUIRE(parent_db != nullptr);

        pid_t child = fork();
        REQUIRE(child >= 0);

        if (child == 0)
        {
            char* cerr = nullptr;
            logosdb_options_t* co = logosdb_options_create();
            logosdb_options_set_dim(co, dim);
            logosdb_options_set_exclusive(co, 1);
            logosdb_t* db = logosdb_open(path.c_str(), co, &cerr);
            logosdb_options_destroy(co);
            if (db)
            {
                logosdb_close(db);
                _exit(0);
            }
            if (cerr)
            {
                bool locked = std::string(cerr).find("locked") != std::string::npos;
                free(cerr);
                _exit(locked ? 0 : 2);
            }
            _exit(3);
        }

        int status = 0;
        REQUIRE(waitpid(child, &status, 0) == child);
        CHECK(WIFEXITED(status));
        CHECK(WEXITSTATUS(status) == 0);

        logosdb_close(parent_db);
        std::filesystem::remove_all(path);
    }

    static std::vector<char> read_file_bytes(const std::string& file_path)
    {
        std::ifstream in(file_path, std::ios::binary);
        REQUIRE(in.good());
        return std::vector<char>(std::istreambuf_iterator<char>(in),
                                 std::istreambuf_iterator<char>());
    }

    static std::vector<uint64_t> random_seed_build_top_k(const std::string& path,
                                                         size_t hnsw_seed,
                                                         bool set_seed,
                                                         int dim,
                                                         int n_vectors,
                                                         int top_k,
                                                         int query_seed)
    {
        std::filesystem::remove_all(path);
        char* err = nullptr;
        logosdb_options_t* o = logosdb_options_create();
        logosdb_options_set_dim(o, dim);
        logosdb_options_set_max_elements(o, static_cast<size_t>(n_vectors + 16));
        logosdb_options_set_ef_search(o, 64);
        logosdb_options_set_distance(o, LOGOSDB_DIST_COSINE);
        if (set_seed)
            logosdb_options_set_random_seed(o, hnsw_seed);
        logosdb_t* db = logosdb_open(path.c_str(), o, &err);
        logosdb_options_destroy(o);
        REQUIRE(db != nullptr);
        if (err)
            free(err);

        for (int i = 0; i < n_vectors; ++i)
        {
            std::vector<float> v = unit_vec(dim, 1000 + i);
            uint64_t id = logosdb_put(db, v.data(), dim, "", nullptr, &err);
            REQUIRE(id < static_cast<uint64_t>(n_vectors + 16));
            if (err)
            {
                free(err);
                err = nullptr;
            }
        }

        std::vector<float> q = unit_vec(dim, query_seed);
        logosdb_search_result_t* sr = logosdb_search(db, q.data(), dim, top_k, &err);
        REQUIRE(sr != nullptr);
        if (err)
        {
            free(err);
            err = nullptr;
        }
        std::vector<uint64_t> ids;
        int n = logosdb_result_count(sr);
        ids.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i)
            ids.push_back(logosdb_result_id(sr, i));
        logosdb_result_free(sr);
        logosdb_close(db);
        return ids;
    }

    TEST_CASE("random_seed: same seed yields identical neighbor lists")
    {
        const int dim = 8;
        const int n_vectors = 48;
        const int top_k = 10;
        const size_t seed = 100;
        std::string path_a = tmp_path("logosdb_test_rs_a");
        std::string path_b = tmp_path("logosdb_test_rs_b");
        auto ids_a = random_seed_build_top_k(path_a, seed, true, dim, n_vectors, top_k, 4242);
        auto ids_b = random_seed_build_top_k(path_b, seed, true, dim, n_vectors, top_k, 4242);
        CHECK(ids_a == ids_b);
        std::filesystem::remove_all(path_a);
        std::filesystem::remove_all(path_b);
    }

    TEST_CASE("random_seed: default matches explicit 100")
    {
        const int dim = 8;
        const int n_vectors = 48;
        const int top_k = 10;
        std::string path_def = tmp_path("logosdb_test_rs_def");
        std::string path_100 = tmp_path("logosdb_test_rs_100");
        auto ids_def = random_seed_build_top_k(path_def, 0, false, dim, n_vectors, top_k, 4242);
        auto ids_100 = random_seed_build_top_k(path_100, 100, true, dim, n_vectors, top_k, 4242);
        CHECK(ids_def == ids_100);
        std::filesystem::remove_all(path_def);
        std::filesystem::remove_all(path_100);
    }

    TEST_CASE("random_seed: different seeds change on-disk index bytes")
    {
        const int dim = 8;
        const int n_vectors = 48;
        const int top_k = 10;
        std::string path_100 = tmp_path("logosdb_test_rs_diff_a");
        std::string path_other = tmp_path("logosdb_test_rs_diff_b");
        (void)random_seed_build_top_k(path_100, 100, true, dim, n_vectors, top_k, 4242);
        (void)random_seed_build_top_k(path_other, 9999, true, dim, n_vectors, top_k, 4242);
        auto idx_100 = read_file_bytes(path_100 + "/hnsw.idx");
        auto idx_other = read_file_bytes(path_other + "/hnsw.idx");
        CHECK(idx_100 != idx_other);
        std::filesystem::remove_all(path_100);
        std::filesystem::remove_all(path_other);
    }

    TEST_CASE("logosdb_set_ef_search rejects out of range")
    {
        std::string path = tmp_path("logosdb_test_ef_range");
        std::filesystem::remove_all(path);
        logosdb::DB db(path, {.dim = 4});
        char* err = nullptr;
        CHECK(logosdb_set_ef_search(db.handle(), 0, &err) == -1);
        if (err)
        {
            CHECK(std::string(err).find("ef_search") != std::string::npos);
            free(err);
            err = nullptr;
        }
        CHECK(logosdb_set_ef_search(db.handle(), 5000, &err) == -1);
        if (err)
            free(err);
        std::filesystem::remove_all(path);
    }

    TEST_CASE("search_filtered: per-query ef_search does not leak")
    {
        std::string path = tmp_path("logosdb_test_ef_leak");
        std::filesystem::remove_all(path);
        const int dim = 4;
        logosdb::DB db(path, {.dim = dim, .ef_search = 64});
        for (int i = 0; i < 6; ++i)
            db.put(unit_vec(dim, 7060 + i));
        auto q = unit_vec(dim, 7061);
        logosdb_id_filter_t f = make_filter();
        f.ef_search = 32;
        (void)db.search_filtered(q, 2, f);
        CHECK(db.get_stats().ef_search == 64);
        std::filesystem::remove_all(path);
    }

    TEST_CASE("search_filtered: allow exact set with ef_search=1")
    {
        std::string path = tmp_path("logosdb_test_allow8");
        std::filesystem::remove_all(path);
        const int dim = 8;
        logosdb::DB db(path, {.dim = dim, .ef_search = 1600});
        std::vector<uint64_t> allow_ids;
        std::vector<std::vector<float>> vecs;
        for (int i = 0; i < 10; ++i)
        {
            vecs.push_back(unit_vec(dim, 7100 + i));
            allow_ids.push_back(db.put(vecs.back(), "v"));
        }
        auto q = vecs[3];
        uint64_t allow8[8];
        for (int i = 0; i < 8; ++i)
            allow8[i] = allow_ids[static_cast<size_t>(i)];
        logosdb_id_filter_t f = make_filter();
        f.allow = allow8;
        f.n_allow = 8;
        f.ef_search = 1;
        auto hits = db.search_filtered(q, 1, f);
        REQUIRE(hits.size() == 1);
        CHECK(hits[0].id == allow_ids[3]);
        std::filesystem::remove_all(path);
    }

    TEST_CASE("search_filtered: min_score cut")
    {
        std::string path = tmp_path("logosdb_test_minscore");
        std::filesystem::remove_all(path);
        const int dim = 8;
        logosdb::DB db(path, {.dim = dim});
        auto v0 = unit_vec(dim, 7200);
        auto v1 = unit_vec(dim, 7201);
        db.put(v0);
        db.put(v1);
        auto hits = db.search(v0, 2);
        REQUIRE(hits.size() == 2);
        logosdb_id_filter_t f = make_filter();
        f.min_score = hits[0].score + 0.01f;
        auto none = db.search_filtered(v0, 5, f);
        CHECK(none.empty());
        REQUIRE(hits[0].score > hits[1].score);
        f.min_score = hits[1].score + 1e-5f;
        auto one = db.search_filtered(v0, 5, f);
        REQUIRE(one.size() == 1);
        CHECK(one[0].id == hits[0].id);
        std::filesystem::remove_all(path);
    }

    TEST_CASE("get_many matches get and rejects tombstone")
    {
        std::string path = tmp_path("logosdb_test_getmany");
        std::filesystem::remove_all(path);
        const int dim = 4;
        logosdb::DB db(path, {.dim = dim, .dtype = LOGOSDB_DTYPE_FLOAT16});
        auto a = unit_vec(dim, 7300);
        auto b = unit_vec(dim, 7301);
        auto c = unit_vec(dim, 7302);
        uint64_t ia = db.put(a);
        uint64_t ib = db.put(b);
        uint64_t ic = db.put(c);
        std::vector<uint64_t> ids{ia, ib, ic};
        auto flat = db.get_many(ids);
        REQUIRE(flat.size() == static_cast<size_t>(dim) * ids.size());
        for (size_t i = 0; i < ids.size(); ++i)
        {
            auto row = db.get(ids[i]);
            for (int d = 0; d < dim; ++d)
            {
                CHECK(std::abs(flat[i * static_cast<size_t>(dim) + static_cast<size_t>(d)] -
                               row.embedding[static_cast<size_t>(d)]) < 1e-3f);
            }
        }
        db.del(ib);
        char* err = nullptr;
        std::vector<float> out(dim * ids.size());
        CHECK(logosdb_get_many(db.handle(), ids.data(), ids.size(), out.data(), out.size(), &err) ==
              -1);
        if (err)
            free(err);
        std::filesystem::remove_all(path);
    }

    TEST_CASE("search_batch matches N search_filtered calls")
    {
        std::string path = tmp_path("logosdb_test_batch_multi_filter");
        std::filesystem::remove_all(path);
        const int dim = 8;
        logosdb::DB db(path, {.dim = dim});
        std::vector<std::vector<float>> vecs;
        for (int i = 0; i < 12; ++i)
        {
            vecs.push_back(unit_vec(dim, 7350 + i));
            db.put(vecs.back());
        }
        const uint64_t deleted_id = 3;
        db.del(deleted_id);
        std::vector<float> flat;
        for (int qi = 0; qi < 4; ++qi)
            flat.insert(flat.end(),
                        vecs[static_cast<size_t>(qi)].begin(),
                        vecs[static_cast<size_t>(qi)].end());

        auto run_case = [&](const char* name,
                            const std::vector<uint64_t>& allow,
                            const std::vector<uint64_t>& deny)
        {
            INFO(name);
            logosdb_id_filter_t f = make_filter();
            f.allow = allow.empty() ? nullptr : const_cast<uint64_t*>(allow.data());
            f.n_allow = allow.size();
            f.deny = deny.empty() ? nullptr : const_cast<uint64_t*>(deny.data());
            f.n_deny = deny.size();
            auto batch = db.search_batch(flat, 4, 3, f);
            for (int qi = 0; qi < 4; ++qi)
            {
                auto one = db.search_filtered(vecs[static_cast<size_t>(qi)], 3, f);
                for (int k = 0; k < 3; ++k)
                {
                    uint64_t bid = batch.ids[static_cast<size_t>(qi) * 3 + static_cast<size_t>(k)];
                    float bs = batch.scores[static_cast<size_t>(qi) * 3 + static_cast<size_t>(k)];
                    if (k < (int)one.size())
                    {
                        CHECK(bid == one[static_cast<size_t>(k)].id);
                        CHECK(bs == doctest::Approx(one[static_cast<size_t>(k)].score));
                    }
                    else
                    {
                        CHECK(bid == UINT64_MAX);
                        CHECK(std::isnan(bs));
                    }
                }
            }
        };

        run_case("allow-only", {0, 1, 2, 4, 5}, {});
        run_case("deny-only", {}, {0, 1});
        run_case("allow+deny", {0, 1, 2, 4, 5}, {1});
        run_case("allow with tombstone", {deleted_id, 0, 1, 2}, {});
        std::filesystem::remove_all(path);
    }

    TEST_CASE("search_batch matches search_filtered and pads")
    {
        std::string path = tmp_path("logosdb_test_batch");
        std::filesystem::remove_all(path);
        const int dim = 8;
        logosdb::DB db(path, {.dim = dim});
        std::vector<std::vector<float>> vecs;
        for (int i = 0; i < 6; ++i)
        {
            vecs.push_back(unit_vec(dim, 7400 + i));
            db.put(vecs.back());
        }
        std::vector<float> flat;
        for (int i = 0; i < 3; ++i)
            flat.insert(flat.end(),
                        vecs[static_cast<size_t>(i)].begin(),
                        vecs[static_cast<size_t>(i)].end());
        logosdb_id_filter_t f = make_filter();
        f.min_score = 2.0f;
        auto batch = db.search_batch(flat, 3, 4, f);
        for (int qi = 0; qi < 3; ++qi)
        {
            auto one = db.search_filtered(vecs[static_cast<size_t>(qi)], 4, f);
            for (int k = 0; k < 4; ++k)
            {
                uint64_t bid = batch.ids[static_cast<size_t>(qi) * 4 + static_cast<size_t>(k)];
                float bs = batch.scores[static_cast<size_t>(qi) * 4 + static_cast<size_t>(k)];
                if (k < (int)one.size())
                {
                    CHECK(bid == one[static_cast<size_t>(k)].id);
                    CHECK(bs == doctest::Approx(one[static_cast<size_t>(k)].score));
                }
                else
                {
                    CHECK(bid == UINT64_MAX);
                    CHECK(std::isnan(bs));
                }
            }
        }
        std::filesystem::remove_all(path);
    }

    TEST_CASE("parse_meta_jsonl_line helper")
    {
        using logosdb::internal::parse_meta_jsonl_line;
        auto bad = parse_meta_jsonl_line("{");
        CHECK(bad.ignored);
        std::string big(1024 * 1024, 'x');
        auto truncated = parse_meta_jsonl_line(std::string_view(big.data(), 256 * 1024));
        CHECK(truncated.ignored);
        auto tomb = parse_meta_jsonl_line(R"({"op":"del","id":0})");
        CHECK(tomb.tombstone);
        CHECK(tomb.del_id == 0);
        CHECK(!tomb.ignored);
    }

    TEST_CASE("search_filtered null allow list error text")
    {
        std::string path = tmp_path("logosdb_test_null_allow");
        std::filesystem::remove_all(path);
        logosdb::DB db(path, {.dim = 4});
        auto v = unit_vec(4, 7555);
        db.put(v);
        char* err = nullptr;
        logosdb_id_filter_t f = make_filter();
        f.n_allow = 3;
        CHECK(logosdb_search_filtered(db.handle(), v.data(), 4, 1, &f, &err) == nullptr);
        REQUIRE(err != nullptr);
        CHECK(std::string(err).find("allow is NULL but n_allow > 0") != std::string::npos);
        free(err);
        std::filesystem::remove_all(path);
    }

    TEST_CASE("truncated vectors.bin rejected at open")
    {
        std::string path = tmp_path("logosdb_test_trunc_vec");
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
        {
            std::ofstream out(path + "/vectors.bin", std::ios::binary);
            std::string sixteen(16, '\0');
            out.write(sixteen.data(), 16);
        }
        char* err = nullptr;
        logosdb_options_t* o = logosdb_options_create();
        logosdb_options_set_dim(o, 4);
        logosdb_t* bad = logosdb_open(path.c_str(), o, &err);
        logosdb_options_destroy(o);
        CHECK(bad == nullptr);
        REQUIRE(err != nullptr);
        CHECK((std::string(err).find("too small") != std::string::npos ||
               std::string(err).find("header") != std::string::npos));
        free(err);

        logosdb::DB good(tmp_path("logosdb_test_trunc_vec_good"), {.dim = 4});
        good.put(unit_vec(4, 7556));
        CHECK(good.count() == 1);
        std::filesystem::remove_all(path);
        std::filesystem::remove_all(tmp_path("logosdb_test_trunc_vec_good"));
    }

    TEST_CASE("search_filtered validation errors")
    {
        std::string path = tmp_path("logosdb_test_filter_err");
        std::filesystem::remove_all(path);
        const int dim = 4;
        logosdb::DB db(path, {.dim = dim});
        auto v = unit_vec(dim, 7500);
        db.put(v);
        char* err = nullptr;
        logosdb_id_filter_t f = make_filter();
        f.n_allow = 1;
        CHECK(logosdb_search_filtered(db.handle(), v.data(), dim, 1, &f, &err) == nullptr);
        if (err)
            free(err);
        err = nullptr;
        uint64_t bad = 99;
        f.allow = &bad;
        f.n_allow = 1;
        CHECK(logosdb_search_filtered(db.handle(), v.data(), dim, 1, &f, &err) == nullptr);
        if (err)
            free(err);
        err = nullptr;
        std::vector<float> nanq = v;
        nanq[0] = std::numeric_limits<float>::quiet_NaN();
        CHECK(logosdb_search_filtered(db.handle(), nanq.data(), dim, 1, nullptr, &err) == nullptr);
        if (err)
            free(err);
        err = nullptr;
        CHECK(logosdb_search_filtered(db.handle(), v.data(), dim, 4097, nullptr, &err) == nullptr);
        if (err)
            free(err);
        err = nullptr;
        logosdb_search_result_t* uncap = logosdb_search(db.handle(), v.data(), dim, 4097, &err);
        CHECK(uncap != nullptr);
        logosdb_result_free(uncap);
        std::filesystem::remove_all(path);
    }

    TEST_CASE("search_filtered ts and null filter")
    {
        std::string path = tmp_path("logosdb_test_filter_ts");
        std::filesystem::remove_all(path);
        const int dim = 8;
        logosdb::DB db(path, {.dim = dim});
        auto q = unit_vec(dim, 7600);
        auto a = unit_vec(dim, 7601);
        auto b = unit_vec(dim, 7602);
        db.put(a, "a", "2025-04-01T10:00:00Z");
        db.put(b, "b", "");
        logosdb_id_filter_t f = make_filter();
        f.skip_empty_ts = 1;
        auto hits = db.search_filtered(q, 5, f);
        for (auto& h : hits)
            CHECK(!h.timestamp.empty());
        f = make_filter();
        f.ts_from = "2025-04-01T00:00:00Z";
        f.ts_to = "2025-04-01T12:00:00Z";
        hits = db.search_filtered(q, 5, f);
        bool saw_a = false;
        for (auto& h : hits)
        {
            if (h.id == 0)
                saw_a = true;
        }
        CHECK(saw_a);
        auto plain = db.search(q, 5);
        auto filt = db.search_filtered(q, 5, make_filter());
        REQUIRE(plain.size() == filt.size());
        for (size_t i = 0; i < plain.size(); ++i)
        {
            CHECK(plain[i].id == filt[i].id);
            CHECK(plain[i].score == doctest::Approx(filt[i].score));
        }
        std::filesystem::remove_all(path);
    }
}

TEST_SUITE("stats_capacity")
{
    TEST_CASE("stats: grow_events and index_capacity")
    {
        std::string path = tmp_path("logosdb_stats_grow");
        std::filesystem::remove_all(path);
        const int dim = 4;
        logosdb::DB db(path, {.dim = dim, .max_elements = 16});
        for (int i = 0; i < 65; ++i)
            db.put(unit_vec(dim, 9600 + i));
        auto s = db.get_stats();
        CHECK(s.grow_events == 3);
        CHECK(s.index_capacity == logosdb_index_capacity(db.handle()));
        CHECK(s.index_capacity == 128);
        std::filesystem::remove_all(path);
    }

    TEST_CASE("stats: tombstone_ratio and compact_hint")
    {
        std::string path = tmp_path("logosdb_stats_tomb");
        std::filesystem::remove_all(path);
        const int dim = 4;
        logosdb::DB db(path, {.dim = dim, .max_elements = 256});
        for (int i = 0; i < 100; ++i)
            db.put(unit_vec(dim, 9700 + i));
        for (int i = 0; i < 40; ++i)
            db.del(static_cast<uint64_t>(i));
        auto s = db.get_stats();
        CHECK(s.tombstones == 40);
        CHECK(s.rows_total == 100);
        CHECK(std::abs(s.tombstone_ratio - 0.4) < 0.01);
        CHECK(s.compact_hint == 1);
        std::filesystem::remove_all(path);
    }

    TEST_CASE("logosdb_stats_ex: LOGOSDB_STATS_V0_BYTES omits new fields")
    {
        std::string path = tmp_path("logosdb_stats_ex");
        std::filesystem::remove_all(path);
        logosdb::DB db(path, {.dim = 4, .max_elements = 16});
        db.put(unit_vec(4, 9800));
        logosdb_stats_t full{};
        REQUIRE(logosdb_stats_ex(db.handle(), &full, LOGOSDB_STATS_V1_BYTES) == 0);
        CHECK(full.grow_events == 0);
        CHECK(full.index_capacity == 0);
        CHECK(full.ef_search == 0);
        logosdb_stats_t all{};
        REQUIRE(logosdb_stats_ex(db.handle(), &all, sizeof(all)) == 0);
        CHECK(all.index_capacity == 16);

        alignas(logosdb_stats_t) unsigned char legacy[LOGOSDB_STATS_V1_BYTES + 16];
        std::memset(legacy, 0xFF, sizeof(legacy));
        REQUIRE(logosdb_stats_ex(db.handle(),
                                 reinterpret_cast<logosdb_stats_t*>(legacy),
                                 LOGOSDB_STATS_V1_BYTES) == 0);
        uint64_t rows_total = 0;
        uint64_t sync_calls = UINT64_MAX;
        std::memcpy(
            &rows_total, legacy + offsetof(logosdb_stats_t, rows_total), sizeof(rows_total));
        std::memcpy(
            &sync_calls, legacy + offsetof(logosdb_stats_t, sync_calls), sizeof(sync_calls));
        CHECK(rows_total == 1);
        CHECK(sync_calls == 0);
        CHECK(static_cast<unsigned char>(legacy[LOGOSDB_STATS_V1_BYTES]) == 0xFF);
        std::filesystem::remove_all(path);
    }
}

TEST_SUITE("capacity")
{
    TEST_CASE("capacity: auto-grow, persist, cap, batch, update, open rules, ts_range")
    {
        const int dim = 8;

        std::string path = tmp_path("logosdb_capacity_grow");
        std::filesystem::remove_all(path);
        logosdb::Options o{};
        o.dim = dim;
        o.max_elements = 16;
        logosdb::DB db(path, o);
        for (int i = 0; i < 20; ++i)
            db.put(unit_vec(dim, 9100 + i), "r" + std::to_string(i));
        CHECK(logosdb_index_capacity(db.handle()) == 32);
        for (int i = 0; i < 20; ++i)
        {
            auto hits = db.search(unit_vec(dim, 9100 + i), 1);
            REQUIRE(hits.size() == 1);
            CHECK(hits[0].id == static_cast<uint64_t>(i));
        }
        db.sync();
        logosdb::DB db2(path, o);
        for (int i = 0; i < 13; ++i)
            db2.put(unit_vec(dim, 9200 + i));
        CHECK(logosdb_index_capacity(db2.handle()) == 64);
        std::filesystem::remove_all(path);

        path = tmp_path("logosdb_capacity_cap");
        std::filesystem::remove_all(path);
        o = logosdb::Options{};
        o.dim = dim;
        o.max_elements = 16;
        o.max_capacity = 20;
        logosdb::DB dbc(path, o);
        for (int i = 0; i < 20; ++i)
            dbc.put(unit_vec(dim, 9300 + i));
        char* err = nullptr;
        uint64_t bad =
            logosdb_put(dbc.handle(), unit_vec(dim, 9399).data(), dim, nullptr, nullptr, &err);
        CHECK(bad == UINT64_MAX);
        CHECK(err != nullptr);
        std::string emsg = err;
        free(err);
        CHECK(emsg.find("hnsw capacity cap exceeded") != std::string::npos);
        CHECK(dbc.count() == 20);
        std::filesystem::remove_all(path);

        path = tmp_path("logosdb_capacity_batch");
        std::filesystem::remove_all(path);
        o = logosdb::Options{};
        o.dim = dim;
        o.max_elements = 16;
        o.max_capacity = 0;
        logosdb::DB dbb(path, o);
        std::vector<float> flat;
        for (int i = 0; i < 40; ++i)
        {
            auto v = unit_vec(dim, 9400 + i);
            flat.insert(flat.end(), v.begin(), v.end());
        }
        auto ids = dbb.put_batch(flat, 40);
        CHECK(ids.size() == 40);
        CHECK(logosdb_index_capacity(dbb.handle()) == 64);
        for (int i = 0; i < 40; ++i)
        {
            auto hits = dbb.search(unit_vec(dim, 9400 + i), 1);
            REQUIRE(!hits.empty());
        }
        std::filesystem::remove_all(path);

        path = tmp_path("logosdb_capacity_update");
        std::filesystem::remove_all(path);
        o.max_elements = 16;
        o.max_capacity = 16;
        logosdb::DB dbu(path, o);
        for (int i = 0; i < 16; ++i)
            dbu.put(unit_vec(dim, 9500 + i));
        CHECK_THROWS_AS(dbu.update(0, unit_vec(dim, 9599), "new"), std::runtime_error);
        auto row = dbu.get(0);
        CHECK(row.text == "");
        std::filesystem::remove_all(path);

        path = tmp_path("logosdb_capacity_open_bad");
        std::filesystem::remove_all(path);
        o.max_elements = 32;
        o.max_capacity = 16;
        CHECK_THROWS_AS(logosdb::DB(path, o), std::runtime_error);

        path = tmp_path("logosdb_capacity_reopen_cap");
        std::filesystem::remove_all(path);
        o.max_elements = 16;
        o.max_capacity = 0;
        {
            logosdb::DB dbf(path, o);
            for (int i = 0; i < 20; ++i)
                dbf.put(unit_vec(dim, 9600 + i));
        }
        o.max_capacity = 8;
        CHECK_THROWS_AS(logosdb::DB(path, o), std::runtime_error);
        std::filesystem::remove_all(path);

        path = tmp_path("logosdb_capacity_ts");
        std::filesystem::remove_all(path);
        o.max_capacity = 0;
        logosdb::DB dbt(path, o);
        auto q = unit_vec(dim, 9700);
        auto a = unit_vec(dim, 9701);
        dbt.put(a, "empty-ts", "");
        char* err2 = nullptr;
        logosdb_search_result_t* plain =
            logosdb_search_ts_range(dbt.handle(), q.data(), dim, 5, nullptr, nullptr, 50, &err2);
        REQUIRE(plain != nullptr);
        bool saw_empty = false;
        for (int i = 0; i < logosdb_result_count(plain); ++i)
        {
            const char* ts = logosdb_result_timestamp(plain, i);
            if (!ts || ts[0] == '\0')
                saw_empty = true;
        }
        logosdb_result_free(plain);
        CHECK(saw_empty);
        err2 = nullptr;
        logosdb_search_result_t* skipped = logosdb_search_ts_range_ex(
            dbt.handle(), q.data(), dim, 5, nullptr, nullptr, 50, 1, &err2);
        REQUIRE(skipped != nullptr);
        for (int i = 0; i < logosdb_result_count(skipped); ++i)
        {
            const char* ts = logosdb_result_timestamp(skipped, i);
            CHECK(ts != nullptr);
            CHECK(ts[0] != '\0');
        }
        logosdb_result_free(skipped);
        std::filesystem::remove_all(path);
    }

    TEST_CASE("capacity: concurrent insert and search")
    {
        std::string path = tmp_path("logosdb_capacity_threads");
        std::filesystem::remove_all(path);
        const int dim = 8;
        logosdb::DB db(path, {.dim = dim, .max_elements = 16});
        std::atomic<bool> stop{false};
        std::atomic<int> nsearch{0};
        std::thread writer(
            [&]()
            {
                for (int i = 0; i < 48; ++i)
                    db.put(unit_vec(dim, 9800 + i));
            });
        std::thread reader(
            [&]()
            {
                auto q = unit_vec(dim, 9800);
                while (!stop.load(std::memory_order_relaxed))
                {
                    (void)db.search(q, 3);
                    nsearch.fetch_add(1, std::memory_order_relaxed);
                }
            });
        writer.join();
        stop.store(true, std::memory_order_relaxed);
        reader.join();
        CHECK(nsearch.load() > 0);
        CHECK(db.count() == 48);
        std::filesystem::remove_all(path);
    }
}

static std::string make_temp_dir(const char* tag)
{
    std::string dir = std::string("/tmp/logosdb_test_") + tag + "_" + std::to_string(::getpid());
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    return dir;
}

TEST_CASE("logosdb_replace overwrites in place without consuming max_elements (#170)")
{
    std::string dir = make_temp_dir("replace_170");
    logosdb_options_t* opts = logosdb_options_create();
    logosdb_options_set_dim(opts, 4);
    logosdb_options_set_max_elements(opts, 4);
    logosdb_options_set_max_capacity(opts, 4);
    logosdb_options_set_distance(opts, LOGOSDB_DIST_COSINE);

    char* err = nullptr;
    logosdb_t* db = logosdb_open(dir.c_str(), opts, &err);
    REQUIRE(db != nullptr);
    REQUIRE(err == nullptr);

    float v0[4] = {1.f, 0.f, 0.f, 0.f};
    float v1[4] = {0.f, 1.f, 0.f, 0.f};
    float v2[4] = {0.f, 0.f, 1.f, 0.f};
    float v3[4] = {0.f, 0.f, 0.f, 1.f};
    CHECK(logosdb_put(db, v0, 4, "r0", "2026-01-01T00:00:00Z", &err) == 0);
    CHECK(logosdb_put(db, v1, 4, "r1", "2026-01-01T00:00:01Z", &err) == 1);
    CHECK(logosdb_put(db, v2, 4, "r2", "2026-01-01T00:00:02Z", &err) == 2);
    CHECK(logosdb_put(db, v3, 4, "r3", "2026-01-01T00:00:03Z", &err) == 3);
    CHECK(logosdb_count(db) == 4);
    CHECK(logosdb_index_capacity(db) == 4);

    // Replace id 1 in place even though capacity is completely full (4/4).
    float v1_new[4] = {0.70710678f, 0.70710678f, 0.f, 0.f};
    CHECK(logosdb_replace(db, 1, v1_new, 4, "r1-updated", "2026-01-02T00:00:00Z", &err) == 0);
    CHECK(err == nullptr);
    CHECK(logosdb_count(db) == 4);
    CHECK(logosdb_count_live(db) == 4);
    CHECK(logosdb_index_capacity(db) == 4);

    logosdb_row_t* row = logosdb_get(db, 1, &err);
    REQUIRE(row != nullptr);
    CHECK(std::string(logosdb_row_text(row)) == "r1-updated");
    CHECK(std::string(logosdb_row_timestamp(row)) == "2026-01-02T00:00:00Z");
    CHECK(logosdb_row_embedding(row)[0] == doctest::Approx(v1_new[0]));
    logosdb_row_free(row);

    // Replace with NULL text/ts preserves existing text/ts.
    float v1_new2[4] = {0.f, 0.70710678f, 0.70710678f, 0.f};
    CHECK(logosdb_replace(db, 1, v1_new2, 4, nullptr, nullptr, &err) == 0);
    row = logosdb_get(db, 1, &err);
    REQUIRE(row != nullptr);
    CHECK(std::string(logosdb_row_text(row)) == "r1-updated");
    CHECK(std::string(logosdb_row_timestamp(row)) == "2026-01-02T00:00:00Z");
    CHECK(logosdb_row_embedding(row)[2] == doctest::Approx(v1_new2[2]));
    logosdb_row_free(row);

    // Reject out-of-range and tombstoned ids.
    CHECK(logosdb_replace(db, 99, v0, 4, "bad", nullptr, &err) == -1);
    REQUIRE(err != nullptr);
    free(err);
    err = nullptr;

    CHECK(logosdb_delete(db, 2, &err) == 0);
    CHECK(logosdb_replace(db, 2, v0, 4, "bad", nullptr, &err) == -1);
    REQUIRE(err != nullptr);
    free(err);
    err = nullptr;

    logosdb_close(db);

    // Reopen durability check.
    db = logosdb_open(dir.c_str(), opts, &err);
    REQUIRE(db != nullptr);
    CHECK(logosdb_count(db) == 4);
    CHECK(logosdb_count_live(db) == 3);
    row = logosdb_get(db, 1, &err);
    REQUIRE(row != nullptr);
    CHECK(std::string(logosdb_row_text(row)) == "r1-updated");
    CHECK(logosdb_row_embedding(row)[2] == doctest::Approx(v1_new2[2]));
    logosdb_row_free(row);

    logosdb_search_result_t* sr = logosdb_search(db, v1_new2, 4, 1, &err);
    REQUIRE(sr != nullptr);
    REQUIRE(logosdb_result_count(sr) == 1);
    CHECK(logosdb_result_id(sr, 0) == 1);
    logosdb_result_free(sr);
    logosdb_close(db);

    // Crash-safe WAL replay test for PENDING_REPLACE.
    {
        logosdb::internal::WriteAheadLog wal;
        std::string werr;
        REQUIRE(wal.open(dir + "/wal.log", werr));
        float v0_wal[4] = {0.f, 0.f, 0.f, 1.f};
        int64_t off =
            wal.append_pending_replace(v0_wal, 4, "wal-replayed", "2026-01-03T00:00:00Z", 0, werr);
        REQUIRE(off >= 0);
        wal.close();
    }
    db = logosdb_open(dir.c_str(), opts, &err);
    REQUIRE(db != nullptr);
    row = logosdb_get(db, 0, &err);
    REQUIRE(row != nullptr);
    CHECK(std::string(logosdb_row_text(row)) == "wal-replayed");
    CHECK(logosdb_row_embedding(row)[3] == doctest::Approx(1.f));
    logosdb_row_free(row);
    logosdb_close(db);

    // Verify logosdb_update semantics are unchanged (returns a new id).
    std::string dir2 = make_temp_dir("update_unchanged_170");
    logosdb_options_set_max_elements(opts, 16);
    logosdb_options_set_max_capacity(opts, 0);
    db = logosdb_open(dir2.c_str(), opts, &err);
    REQUIRE(db != nullptr);
    uint64_t id0 = logosdb_put(db, v0, 4, "orig", nullptr, &err);
    uint64_t id1 = logosdb_update(db, id0, v1, 4, "upd", nullptr, &err);
    CHECK(id1 != id0);
    CHECK(id1 == 1);
    logosdb_close(db);
    logosdb_options_destroy(opts);
}

TEST_CASE("experimental external keys upsert_by_key (#143)")
{
    std::string dir = make_temp_dir("keys_143");
    logosdb_options_t* opts = logosdb_options_create();
    logosdb_options_set_dim(opts, 4);
    logosdb_options_set_distance(opts, LOGOSDB_DIST_COSINE);

    char* err = nullptr;
    logosdb_t* db = logosdb_open(dir.c_str(), opts, &err);
    REQUIRE(db != nullptr);

    float v1[4] = {1.f, 0.f, 0.f, 0.f};
    float v2[4] = {0.f, 1.f, 0.f, 0.f};
    uint64_t id_a =
        logosdb_upsert_by_key(db, "doc:alpha", v1, 4, "v1", "2026-01-01T00:00:00Z", &err);
    REQUIRE(id_a == 0);
    CHECK(logosdb_count(db) == 1);

    // Upsert same key reuses the slot in place.
    uint64_t id_a2 =
        logosdb_upsert_by_key(db, "doc:alpha", v2, 4, "v2", "2026-01-02T00:00:00Z", &err);
    CHECK(id_a2 == id_a);
    CHECK(logosdb_count(db) == 1);
    CHECK(logosdb_count_live(db) == 1);

    uint64_t resolved = 999;
    CHECK(logosdb_get_id_by_key(db, "doc:alpha", &resolved, &err) == 1);
    CHECK(resolved == id_a);
    CHECK(logosdb_get_id_by_key(db, "doc:missing", &resolved, &err) == 0);

    logosdb_row_t* row = logosdb_get_by_key(db, "doc:alpha", &err);
    REQUIRE(row != nullptr);
    CHECK(logosdb_row_id(row) == id_a);
    CHECK(std::string(logosdb_row_text(row)) == "v2");
    logosdb_row_free(row);
    logosdb_close(db);

    // Reopen durability.
    db = logosdb_open(dir.c_str(), opts, &err);
    REQUIRE(db != nullptr);
    row = logosdb_get_by_key(db, "doc:alpha", &err);
    REQUIRE(row != nullptr);
    CHECK(logosdb_row_id(row) == id_a);
    CHECK(std::string(logosdb_row_text(row)) == "v2");
    logosdb_row_free(row);

    // Delete by key.
    CHECK(logosdb_delete_by_key(db, "doc:alpha", &err) == 0);
    CHECK(logosdb_get_id_by_key(db, "doc:alpha", &resolved, &err) == 0);
    CHECK(logosdb_count_live(db) == 0);

    // Re-upsert allocates a new live id.
    uint64_t id_a3 = logosdb_upsert_by_key(db, "doc:alpha", v1, 4, "v3", nullptr, &err);
    CHECK(id_a3 == 1);
    CHECK(logosdb_count_live(db) == 1);

    // logosdb_delete(id) also unbinds key.
    CHECK(logosdb_delete(db, id_a3, &err) == 0);
    CHECK(logosdb_get_id_by_key(db, "doc:alpha", &resolved, &err) == 0);

    logosdb_close(db);
    logosdb_options_destroy(opts);
}

TEST_CASE("experimental optional payload.bin (#171)")
{
    std::string dir = make_temp_dir("payload_171");
    logosdb_options_t* opts = logosdb_options_create();
    logosdb_options_set_dim(opts, 4);
    logosdb_options_set_distance(opts, LOGOSDB_DIST_COSINE);

    char* err = nullptr;
    logosdb_t* db = logosdb_open(dir.c_str(), opts, &err);
    REQUIRE(db != nullptr);

    float v0[4] = {1.f, 0.f, 0.f, 0.f};
    float v1[4] = {0.99f, 0.1f, 0.f, 0.f};
    float v2[4] = {0.98f, 0.f, 0.2f, 0.f};
    float v3[4] = {0.97f, 0.f, 0.f, 0.25f};
    CHECK(logosdb_put(db, v0, 4, "p0", nullptr, &err) == 0);
    CHECK(logosdb_put(db, v1, 4, "p1", nullptr, &err) == 1);
    CHECK(logosdb_put(db, v2, 4, "p2", nullptr, &err) == 2);
    CHECK(logosdb_put(db, v3, 4, "p3", nullptr, &err) == 3);

    // Absent payload.bin: get_payload returns 0, active predicate returns 0 hits without error.
    logosdb_payload_t out{};
    CHECK(logosdb_get_payload(db, 0, &out, &err) == 0);
    logosdb_payload_filter_t f{};
    logosdb_payload_filter_init(&f);
    f.has_label = 1;
    f.label = 7;
    logosdb_search_result_t* empty_sr = logosdb_search_payload(db, v0, 4, 4, &f, &err);
    REQUIRE(empty_sr != nullptr);
    CHECK(logosdb_result_count(empty_sr) == 0);
    logosdb_result_free(empty_sr);

    // Set payloads.
    logosdb_payload_t p0{1, 0.5f, 0x03ULL, 0, {}};
    logosdb_payload_t p1{2, 1.5f, 0x05ULL, 0, {}};
    logosdb_payload_t p2{1, 2.5f, 0x06ULL, 0, {}};
    logosdb_payload_t p3{3, 3.5f, 0x08ULL, 0, {}};
    CHECK(logosdb_set_payload(db, 0, &p0, &err) == 0);
    CHECK(logosdb_set_payload(db, 1, &p1, &err) == 0);
    CHECK(logosdb_set_payload(db, 2, &p2, &err) == 0);
    CHECK(logosdb_set_payload(db, 3, &p3, &err) == 0);

    // Bounds check out-of-range id.
    CHECK(logosdb_set_payload(db, 99, &p0, &err) == -1);
    REQUIRE(err != nullptr);
    free(err);
    err = nullptr;

    // Filter by label == 1 -> ids 0 and 2.
    logosdb_payload_filter_init(&f);
    f.has_label = 1;
    f.label = 1;
    logosdb_search_result_t* sr = logosdb_search_payload(db, v0, 4, 4, &f, &err);
    REQUIRE(sr != nullptr);
    CHECK(logosdb_result_count(sr) == 2);
    for (int i = 0; i < logosdb_result_count(sr); ++i)
    {
        uint64_t hit_id = logosdb_result_id(sr, i);
        CHECK((hit_id == 0 || hit_id == 2));
    }
    logosdb_result_free(sr);

    // Filter by tag_bits_all == 0x02 and tag_bits_none == 0x04 -> only id 0.
    logosdb_payload_filter_init(&f);
    f.tag_bits_all = 0x02ULL;
    f.tag_bits_none = 0x04ULL;
    sr = logosdb_search_payload(db, v0, 4, 4, &f, &err);
    REQUIRE(sr != nullptr);
    REQUIRE(logosdb_result_count(sr) == 1);
    CHECK(logosdb_result_id(sr, 0) == 0);
    logosdb_result_free(sr);

    logosdb_close(db);

    // Reopen durability.
    db = logosdb_open(dir.c_str(), opts, &err);
    REQUIRE(db != nullptr);
    CHECK(logosdb_get_payload(db, 2, &out, &err) == 1);
    CHECK(out.label == 1);
    CHECK(out.y == doctest::Approx(2.5f));
    CHECK(out.tag_bits == 0x06ULL);
    CHECK((out.flags & LOGOSDB_PAYLOAD_FLAG_PRESENT) != 0);

    logosdb_payload_filter_init(&f);
    f.tag_bits_any = 0x08ULL;
    sr = logosdb_search_payload(db, v0, 4, 4, &f, &err);
    REQUIRE(sr != nullptr);
    REQUIRE(logosdb_result_count(sr) == 1);
    CHECK(logosdb_result_id(sr, 0) == 3);
    logosdb_result_free(sr);

    logosdb_close(db);
    logosdb_options_destroy(opts);
}
