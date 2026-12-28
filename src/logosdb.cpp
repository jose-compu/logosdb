#include "hnsw_index.h"
#include "key_store.h"
#include "line_parse.h"
#include "metadata.h"
#include "payload_store.h"
#include "platform.h"
#include "storage.h"
#include "wal.h"

#include <logosdb/logosdb.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

using namespace logosdb::internal;

/* ── Internal DB struct ────────────────────────────────────────────── */

struct ProducerTag
{
    std::string model_id;
    std::string point;
    int dim = 0;
    int dtype = LOGOSDB_DTYPE_FLOAT32;
    bool present = false;
};

struct logosdb_t
{
    VectorStorage vectors;
    MetadataStore meta;
    HnswIndex index;
    WriteAheadLog wal;
    KeyStore keys;
    PayloadStore payloads;
    std::mutex mu;
    ProducerTag producer;
    int dim = 0;
    size_t max_capacity = 0;
    int distance = LOGOSDB_DIST_IP;
    int dtype = LOGOSDB_DTYPE_FLOAT32;
    std::atomic<uint64_t> st_put_ok{0};
    std::atomic<uint64_t> st_put_fail{0};
    std::atomic<uint64_t> st_put_batch_ok{0};
    std::atomic<uint64_t> st_put_batch_fail{0};
    std::atomic<uint64_t> st_search_ok{0};
    std::atomic<uint64_t> st_search_fail{0};
    std::atomic<uint64_t> st_search_ts_ok{0};
    std::atomic<uint64_t> st_search_ts_fail{0};
    std::atomic<uint64_t> st_delete_ok{0};
    std::atomic<uint64_t> st_delete_fail{0};
    std::atomic<uint64_t> st_update_ok{0};
    std::atomic<uint64_t> st_update_fail{0};
    std::atomic<uint64_t> st_sync{0};
    int ef_search = 1600;
    size_t max_text = 0;
    platform::ExclusiveFileLock exclusive_lock{};
};

struct logosdb_options_t
{
    int dim = 0;
    size_t max_elements = 1000000;
    size_t max_capacity = 0;
    int ef_construction = 200;
    int M = 16;
    int ef_search = 1600;
    int distance = 0; /* LOGOSDB_DIST_IP default */
    int dtype = 0;    /* LOGOSDB_DTYPE_FLOAT32 default */
    size_t max_text = 0;
    int exclusive = 0;
    size_t random_seed = 100;
    bool has_producer = false;
    std::string producer_model_id;
    std::string producer_point;
    int producer_dim = 0;
    int producer_dtype = LOGOSDB_DTYPE_FLOAT32;
};

struct logosdb_search_result_t
{
    struct Hit
    {
        uint64_t id;
        float score;
        std::string text;
        std::string timestamp;
    };
    std::vector<Hit> hits;
};

struct logosdb_row_t
{
    uint64_t id = 0;
    int dim = 0;
    std::vector<float> embedding;
    std::string text;
    std::string timestamp;
};

/* ── Helpers ───────────────────────────────────────────────────────── */

static void set_err(char** errptr, const std::string& msg)
{
    if (errptr)
    {
        *errptr = platform::string_duplicate(msg.c_str());
    }
}

static const char k_ef_search_range_err[] = "ef_search must be from 1 to 4096";

static bool ef_in_capped_range(int ef)
{
    return ef >= 1 && ef <= LOGOSDB_EF_SEARCH_MAX;
}

static bool
vectors_file_empty_or_uninitialized(const std::string& path, int expect_dim, std::string& err)
{
    std::error_code ec;
    if (!std::filesystem::exists(path, ec))
        return true;
    struct stat st
    {
    };
    if (stat(path.c_str(), &st) != 0)
    {
        err = std::string("stat vectors.bin: ") + strerror(errno);
        return false;
    }
    const size_t sz = static_cast<size_t>(st.st_size);
    if (sz == 0 || sz < sizeof(StorageHeader))
        return true;
    StorageHeader hdr{};
    FILE* f = fopen(path.c_str(), "rb");
    if (!f)
    {
        err = "cannot open vectors.bin";
        return false;
    }
    const size_t n = fread(&hdr, 1, sizeof(hdr), f);
    fclose(f);
    if (n != sizeof(hdr))
        return true;
    if (hdr.magic != 0x4C4F474FU)
    {
        if (sz <= sizeof(StorageHeader))
            return true;
        err = "vectors.bin bad magic";
        return false;
    }
    if (hdr.n_rows > 0)
        return false;
    if (hdr.dim > 0 && expect_dim > 0 && static_cast<int>(hdr.dim) != expect_dim)
    {
        err = "dimension mismatch (file=" + std::to_string(hdr.dim) +
              " requested=" + std::to_string(expect_dim) + ")";
        return false;
    }
    return true;
}

int logosdb_l2_normalize(float* vec, int dim);

/* ── Options ───────────────────────────────────────────────────────── */

logosdb_options_t* logosdb_options_create(void)
{
    return new logosdb_options_t();
}

void logosdb_options_destroy(logosdb_options_t* opts)
{
    delete opts;
}

void logosdb_options_set_dim(logosdb_options_t* o, int d)
{
    if (o && d > 0)
        o->dim = d;
}
void logosdb_options_set_max_elements(logosdb_options_t* o, size_t n)
{
    if (o && n > 0)
        o->max_elements = n;
}

void logosdb_options_set_max_capacity(logosdb_options_t* o, size_t n)
{
    if (o)
        o->max_capacity = n;
}
void logosdb_options_set_ef_construction(logosdb_options_t* o, int e)
{
    if (o && e > 0)
        o->ef_construction = e;
}
void logosdb_options_set_M(logosdb_options_t* o, int m)
{
    if (o && m > 0)
        o->M = m;
}
void logosdb_options_set_ef_search(logosdb_options_t* o, int e)
{
    if (o && e > 0)
        o->ef_search = e;
}

int logosdb_options_set_distance(logosdb_options_t* o, int metric)
{
    if (!o)
        return -1;
    if (metric < 0 || metric > 2)
        return -1; /* Invalid metric */
    o->distance = metric;
    return 0;
}

int logosdb_options_set_dtype(logosdb_options_t* o, int dtype)
{
    if (!o)
        return -1;
    if (dtype < 0 || dtype > 2)
        return -1; /* Invalid dtype */
    o->dtype = dtype;
    return 0;
}

void logosdb_options_set_max_text(logosdb_options_t* o, size_t max_bytes)
{
    if (o)
        o->max_text = max_bytes;
}

void logosdb_options_set_exclusive(logosdb_options_t* o, int exclusive)
{
    if (o)
        o->exclusive = exclusive ? 1 : 0;
}

void logosdb_options_set_random_seed(logosdb_options_t* o, size_t seed)
{
    if (o)
        o->random_seed = seed;
}

static bool producer_string_valid(const char* s, size_t max_len, std::string& err)
{
    if (!s || s[0] == '\0')
    {
        err = "producer model_id/point must not be empty";
        return false;
    }
    size_t n = std::strlen(s);
    if (n > max_len)
    {
        err = "producer field too long";
        return false;
    }
    if (std::memchr(s, '\0', n) != nullptr)
    {
        err = "producer field contains NUL";
        return false;
    }
    return true;
}

static const char* dtype_to_producer_string(int dtype)
{
    if (dtype == LOGOSDB_DTYPE_FLOAT32)
        return "float32";
    if (dtype == LOGOSDB_DTYPE_FLOAT16)
        return "float16";
    return nullptr;
}

static bool producer_dtype_from_string(const std::string& s, int& out_dtype)
{
    if (s == "float32")
    {
        out_dtype = LOGOSDB_DTYPE_FLOAT32;
        return true;
    }
    if (s == "float16")
    {
        out_dtype = LOGOSDB_DTYPE_FLOAT16;
        return true;
    }
    return false;
}

static std::string producer_mismatch_message(const ProducerTag& expected, const ProducerTag& got)
{
    const char* ed = dtype_to_producer_string(expected.dtype);
    const char* gd = dtype_to_producer_string(got.dtype);
    if (!ed)
        ed = "invalid";
    if (!gd)
        gd = "invalid";
    return "producer mismatch: expected model_id=\"" + expected.model_id + "\" point=\"" +
           expected.point + "\" dim=" + std::to_string(expected.dim) + " dtype=" + ed +
           ", got model_id=\"" + got.model_id + "\" point=\"" + got.point +
           "\" dim=" + std::to_string(got.dim) + " dtype=" + gd;
}

static bool load_producer_json(const std::string& path, ProducerTag& out, std::string& err)
{
    std::ifstream in(path);
    if (!in)
    {
        err = "producer.json: cannot open file";
        return false;
    }
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    try
    {
        auto j = nlohmann::json::parse(content);
        if (!j.is_object())
        {
            err = "producer.json: expected JSON object";
            return false;
        }
        if (j.value("v", 0) != 1)
        {
            err = "producer.json: unsupported version";
            return false;
        }
        out.model_id = j.at("model_id").get<std::string>();
        out.point = j.at("point").get<std::string>();
        out.dim = j.at("dim").get<int>();
        std::string dt = j.at("dtype").get<std::string>();
        if (!producer_dtype_from_string(dt, out.dtype))
        {
            err = "producer.json: invalid dtype";
            return false;
        }
        out.present = true;
        return true;
    }
    catch (const nlohmann::json::exception& e)
    {
        err = std::string("producer.json: ") + e.what();
        return false;
    }
}

static bool
write_producer_json_atomic(const std::string& db_path, const ProducerTag& tag, std::string& err)
{
    const char* dt = dtype_to_producer_string(tag.dtype);
    if (!dt)
    {
        err = "producer dtype must be float32 or float16";
        return false;
    }
    nlohmann::json j;
    j["v"] = 1;
    j["model_id"] = tag.model_id;
    j["point"] = tag.point;
    j["dim"] = tag.dim;
    j["dtype"] = dt;
    const std::string tmp = db_path + "/producer.json.tmp";
    const std::string final = db_path + "/producer.json";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs)
        {
            err = "producer.json: cannot write tmp";
            return false;
        }
        const std::string body = j.dump();
        ofs.write(body.data(), static_cast<std::streamsize>(body.size()));
        ofs.flush();
        if (!ofs)
        {
            err = "producer.json: write failed";
            return false;
        }
    }
#ifndef _WIN32
    {
        int fd = ::open(tmp.c_str(), O_RDONLY);
        if (fd < 0)
        {
            err = std::string("producer.json: fsync open: ") + strerror(errno);
            return false;
        }
        if (platform::file_sync(fd) != 0)
        {
            const int e = errno;
            ::close(fd);
            err = std::string("producer.json: fsync: ") + strerror(e);
            return false;
        }
        ::close(fd);
    }
#endif
    std::error_code ec;
    std::filesystem::rename(tmp, final, ec);
    if (ec)
    {
        err = std::string("producer.json: rename: ") + ec.message();
        return false;
    }
    return true;
}

static ProducerTag resolve_open_producer(const logosdb_options_t* opts, std::string& err)
{
    ProducerTag p;
    p.model_id = opts->producer_model_id;
    p.point = opts->producer_point;
    p.dim = opts->producer_dim > 0 ? opts->producer_dim : opts->dim;
    p.dtype = (opts->producer_dtype == LOGOSDB_DTYPE_FLOAT32 ||
               opts->producer_dtype == LOGOSDB_DTYPE_FLOAT16)
                  ? opts->producer_dtype
                  : opts->dtype;
    p.present = true;
    if (p.dtype != LOGOSDB_DTYPE_FLOAT32 && p.dtype != LOGOSDB_DTYPE_FLOAT16)
    {
        err = "producer dtype must be float32 or float16";
        return {};
    }
    if (p.dim != opts->dim)
    {
        err = "producer dim does not match database dim";
        return {};
    }
    if (p.dtype != opts->dtype)
    {
        err = "producer dtype does not match storage dtype";
        return {};
    }
    return p;
}

int logosdb_options_set_producer(logosdb_options_t* opts, const logosdb_producer_t* producer)
{
    if (!opts)
        return -1;
    if (!producer)
    {
        opts->has_producer = false;
        opts->producer_model_id.clear();
        opts->producer_point.clear();
        opts->producer_dim = 0;
        opts->producer_dtype = LOGOSDB_DTYPE_FLOAT32;
        return 0;
    }
    std::string err;
    if (!producer_string_valid(producer->model_id, 256, err))
        return -1;
    if (!producer_string_valid(producer->point, 128, err))
        return -1;
    if (producer->dtype != LOGOSDB_DTYPE_FLOAT32 && producer->dtype != LOGOSDB_DTYPE_FLOAT16)
        return -1;
    opts->has_producer = true;
    opts->producer_model_id = producer->model_id;
    opts->producer_point = producer->point;
    opts->producer_dim = producer->dim;
    opts->producer_dtype = producer->dtype;
    return 0;
}

int logosdb_producer_get(const logosdb_t* db,
                         char* model_id,
                         size_t model_id_cap,
                         char* point,
                         size_t point_cap,
                         int* dim,
                         int* dtype)
{
    if (!db)
        return -1;
    if (!db->producer.present)
        return 0;
    if (!model_id || !point || !dim || !dtype)
        return -1;
    if (model_id_cap < db->producer.model_id.size() + 1 ||
        point_cap < db->producer.point.size() + 1)
        return -1;
    std::memcpy(model_id, db->producer.model_id.c_str(), db->producer.model_id.size() + 1);
    std::memcpy(point, db->producer.point.c_str(), db->producer.point.size() + 1);
    *dim = db->producer.dim;
    *dtype = db->producer.dtype;
    return 1;
}

int logosdb_check_producer(const logosdb_t* db, const logosdb_producer_t* producer, char** errptr)
{
    if (!db || !producer)
    {
        set_err(errptr, "invalid arguments");
        return -1;
    }
    logosdb_options_t tmp{};
    tmp.dim = db->dim;
    tmp.dtype = db->dtype;
    tmp.producer_model_id = producer->model_id ? producer->model_id : "";
    tmp.producer_point = producer->point ? producer->point : "";
    tmp.producer_dim = producer->dim;
    tmp.producer_dtype = producer->dtype;
    tmp.has_producer = true;
    std::string resolve_err;
    ProducerTag want = resolve_open_producer(&tmp, resolve_err);
    if (!resolve_err.empty())
    {
        set_err(errptr, resolve_err);
        return -1;
    }
    if (!db->producer.present)
    {
        set_err(errptr, "producer mismatch: database has no producer tag");
        return -1;
    }
    if (want.model_id != db->producer.model_id || want.point != db->producer.point ||
        want.dim != db->producer.dim || want.dtype != db->producer.dtype)
    {
        set_err(errptr, producer_mismatch_message(want, db->producer));
        return -1;
    }
    return 0;
}

static size_t text_byte_length(const char* text)
{
    return text ? std::strlen(text) : 0;
}

static bool text_exceeds_max_text(size_t max_text, const char* text, std::string& err)
{
    if (max_text == 0)
        return false;
    if (text_byte_length(text) > max_text)
    {
        err = "text exceeds max_text limit";
        return true;
    }
    return false;
}

static void destroy_db(logosdb_t* db)
{
    if (!db)
        return;
    platform::exclusive_file_lock_release(db->exclusive_lock);
    delete db;
}

/* ── Lifecycle ─────────────────────────────────────────────────────── */

logosdb_t* logosdb_open(const char* path, const logosdb_options_t* opts, char** errptr)
{
    if (!path || !opts || opts->dim <= 0)
    {
        set_err(errptr, "invalid arguments: path and dim > 0 required");
        return nullptr;
    }

    if (!ef_in_capped_range(opts->ef_search))
    {
        set_err(errptr, k_ef_search_range_err);
        return nullptr;
    }

    std::filesystem::create_directories(path);

    platform::ExclusiveFileLock ex_lock;
    if (opts->exclusive)
    {
        std::string lock_err;
        std::string lock_path = std::string(path) + "/logosdb.lock";
        if (!platform::exclusive_file_lock_open(lock_path, ex_lock, lock_err))
        {
            set_err(errptr, lock_err);
            return nullptr;
        }
    }

    auto db = new logosdb_t();
    db->dim = opts->dim;
    db->max_text = opts->max_text;
    db->exclusive_lock = ex_lock;
    ex_lock = {};
    std::string err;

    std::string vec_path = std::string(path) + "/vectors.bin";
    std::string meta_path = std::string(path) + "/meta.jsonl";
    std::string idx_path = std::string(path) + "/hnsw.idx";
    std::string wal_path = std::string(path) + "/wal.log";
    std::string producer_path = std::string(path) + "/producer.json";

    std::error_code fs_ec;
    bool vec_exists = std::filesystem::exists(vec_path, fs_ec);
    const bool prod_file_exists = std::filesystem::exists(producer_path, fs_ec);

    if (prod_file_exists && vec_exists)
    {
        struct stat st
        {
        };
        if (stat(vec_path.c_str(), &st) == 0 && st.st_size > 0 &&
            static_cast<size_t>(st.st_size) < sizeof(StorageHeader))
        {
            std::filesystem::remove(vec_path, fs_ec);
            vec_exists = false;
        }
    }

    ProducerTag disk_prod;
    if (prod_file_exists)
    {
        if (!load_producer_json(producer_path, disk_prod, err))
        {
            set_err(errptr, err);
            destroy_db(db);
            return nullptr;
        }
    }

    ProducerTag open_prod;
    if (opts->has_producer)
    {
        open_prod = resolve_open_producer(opts, err);
        if (!err.empty())
        {
            set_err(errptr, err);
            destroy_db(db);
            return nullptr;
        }
        if (!prod_file_exists)
        {
            if (vec_exists && !vectors_file_empty_or_uninitialized(vec_path, opts->dim, err))
            {
                set_err(errptr,
                        err.empty() ? "producer mismatch: database has no producer tag" : err);
                destroy_db(db);
                return nullptr;
            }
            db->producer = open_prod;
        }
        else if (prod_file_exists)
        {
            if (open_prod.model_id != disk_prod.model_id || open_prod.point != disk_prod.point ||
                open_prod.dim != disk_prod.dim || open_prod.dtype != disk_prod.dtype)
            {
                set_err(errptr, producer_mismatch_message(open_prod, disk_prod));
                destroy_db(db);
                return nullptr;
            }
            db->producer = disk_prod;
        }
    }
    else if (prod_file_exists)
    {
        if (disk_prod.dim != opts->dim)
        {
            set_err(errptr, "producer dim does not match database dim");
            destroy_db(db);
            return nullptr;
        }
        if (disk_prod.dtype != opts->dtype)
        {
            set_err(errptr, "producer dtype does not match storage dtype");
            destroy_db(db);
            return nullptr;
        }
        db->producer = disk_prod;
    }

    const bool write_producer_after_vectors =
        opts->has_producer && !prod_file_exists && db->producer.present;
    ProducerTag producer_to_write = db->producer;

    StorageDtype dtype = static_cast<StorageDtype>(opts->dtype);
    if (!db->vectors.open(vec_path, opts->dim, dtype, err))
    {
        set_err(errptr, err);
        destroy_db(db);
        return nullptr;
    }
    if (write_producer_after_vectors)
    {
        if (!write_producer_json_atomic(path, producer_to_write, err))
        {
            set_err(errptr, err);
            destroy_db(db);
            return nullptr;
        }
    }
    if (!db->meta.open(meta_path, err))
    {
        set_err(errptr, err);
        destroy_db(db);
        return nullptr;
    }

    db->max_capacity = opts->max_capacity;

    HnswParams hp;
    hp.dim = opts->dim;
    hp.max_elements = opts->max_elements;
    hp.max_capacity = opts->max_capacity;
    hp.ef_construction = opts->ef_construction;
    hp.M = opts->M;
    hp.ef_search = opts->ef_search;
    hp.distance = opts->distance;
    hp.random_seed = opts->random_seed;

    if (!db->index.open(idx_path, hp, err))
    {
        set_err(errptr, err);
        destroy_db(db);
        return nullptr;
    }
    db->ef_search = opts->ef_search;

    // Open WAL and replay any pending entries for atomic recovery.
    if (!db->wal.open(wal_path, err))
    {
        set_err(errptr, err);
        destroy_db(db);
        return nullptr;
    }

    // Replay pending WAL entries to ensure consistency.
    bool replayed_replace = false;
    int replayed = db->wal.replay_pending(
        [&db, &replayed_replace](const WALEntry& entry, std::string& replay_err) -> bool
        {
            if (entry.state == WALState::PENDING_REPLACE)
            {
                if (entry.expected_id >= db->vectors.n_rows())
                {
                    replay_err = "wal replay replace: id out of range (" +
                                 std::to_string(entry.expected_id) + ")";
                    return false;
                }
                if (db->meta.is_deleted(entry.expected_id))
                {
                    // Row was subsequently deleted; nothing to apply.
                    return true;
                }
                if (!db->vectors.overwrite(
                        entry.expected_id, entry.vector.data(), (int)entry.dim, replay_err))
                    return false;
                if (!db->meta.replace(
                        entry.expected_id, entry.text.c_str(), entry.timestamp.c_str(), replay_err))
                    return false;
                if (db->index.has_label(entry.expected_id) &&
                    !db->index.is_deleted(entry.expected_id))
                {
                    if (!db->index.replace(entry.expected_id, entry.vector.data(), replay_err))
                        return false;
                }
                replayed_replace = true;
                return true;
            }

            // Validate: expected_id should match current row count
            if (entry.expected_id != db->vectors.n_rows())
            {
                replay_err = "wal replay: expected_id mismatch (" +
                             std::to_string(entry.expected_id) + " vs " +
                             std::to_string(db->vectors.n_rows()) + ")";
                return false;
            }

            // Replay vector
            uint64_t vid = db->vectors.append(entry.vector.data(), (int)entry.dim, replay_err);
            if (vid == UINT64_MAX)
                return false;

            // Replay metadata
            uint64_t mid = db->meta.append(entry.text.c_str(), entry.timestamp.c_str(), replay_err);
            if (mid == UINT64_MAX)
                return false;

            // Replay index
            if (!db->index.add(vid, entry.vector.data(), replay_err))
            {
                return false;
            }

            return true;
        },
        err);

    if (replayed < 0)
    {
        set_err(errptr, "wal replay: " + err);
        destroy_db(db);
        return nullptr;
    }

    // Backfill index if vector storage has more rows than the index (e.g. crash recovery).
    size_t n_vec = db->vectors.n_rows();
    size_t n_idx = db->index.count();
    bool backfilled = false;
    if (n_vec > n_idx)
    {
        std::vector<float> float32_row(db->dim);
        for (size_t i = n_idx; i < n_vec; ++i)
        {
            db->vectors.row_to_float32(i, float32_row.data());
            if (!db->index.add(i, float32_row.data(), err))
            {
                set_err(errptr, "backfill index: " + err);
                destroy_db(db);
                return nullptr;
            }
        }
        backfilled = true;
    }

    // Re-apply deletion marks. If we just rebuilt (part of) the index from the
    // vector store, or if the index file was out of sync with the metadata
    // tombstone log, we may have live slots for rows the metadata log says are
    // deleted. Replay the tombstone set onto the index (skip entries already
    // marked to tolerate normal reopens).
    for (uint64_t id : db->meta.deleted_ids())
    {
        if (!db->index.has_label(id))
            continue;
        if (db->index.is_deleted(id))
            continue;
        if (!db->index.mark_deleted(id, err))
        {
            set_err(errptr, "replay tombstone: " + err);
            destroy_db(db);
            return nullptr;
        }
    }

    if (backfilled || replayed_replace)
        db->index.save(err);

    const std::string keys_path = std::string(path) + "/keys.jsonl";
    if (!db->keys.open(
            keys_path,
            [&db](uint64_t id) -> bool {
                return id < db->vectors.n_rows() && !db->meta.is_deleted(id) &&
                       !db->index.is_deleted(id);
            },
            err))
    {
        set_err(errptr, err);
        destroy_db(db);
        return nullptr;
    }

    const std::string payload_path = std::string(path) + "/payload.bin";
    if (!db->payloads.open(payload_path, err))
    {
        set_err(errptr, err);
        destroy_db(db);
        return nullptr;
    }

    db->distance = opts->distance;
    db->dtype = (int)db->vectors.dtype();

    return db;
}

void logosdb_close(logosdb_t* db)
{
    if (!db)
        return;
    std::string err;
    db->wal.sync(err);  // Ensure WAL is durable before closing other stores
    db->index.save(err);
    db->vectors.sync(err);
    db->meta.sync(err);
    db->keys.sync(err);
    db->keys.close();
    db->payloads.close();
    db->wal.close();
    platform::exclusive_file_lock_release(db->exclusive_lock);
    delete db;
}

int logosdb_sync(logosdb_t* db, char** errptr)
{
    if (!db)
    {
        set_err(errptr, "null db");
        return -1;
    }
    std::lock_guard<std::mutex> lock(db->mu);
    std::string err;
    if (!db->wal.sync(err))
    {
        set_err(errptr, "wal sync: " + err);
        return -1;
    }
    if (!db->index.save(err))
    {
        set_err(errptr, "index save: " + err);
        return -1;
    }
    if (!db->vectors.sync(err))
    {
        set_err(errptr, "vectors sync: " + err);
        return -1;
    }
    if (!db->meta.sync(err))
    {
        set_err(errptr, "meta sync: " + err);
        return -1;
    }
    if (!db->keys.sync(err))
    {
        set_err(errptr, "keys sync: " + err);
        return -1;
    }
    db->st_sync.fetch_add(1, std::memory_order_relaxed);
    return 0;
}

/* ── Write ─────────────────────────────────────────────────────────── */

uint64_t logosdb_put(logosdb_t* db,
                     const float* embedding,
                     int dim,
                     const char* text,
                     const char* timestamp,
                     char** errptr)
{
    if (!db || !embedding)
    {
        set_err(errptr, "null db or embedding");
        if (db)
            db->st_put_fail.fetch_add(1, std::memory_order_relaxed);
        return UINT64_MAX;
    }
    if (dim != db->dim)
    {
        set_err(errptr, "dimension mismatch");
        db->st_put_fail.fetch_add(1, std::memory_order_relaxed);
        return UINT64_MAX;
    }

    std::string err;
    if (text_exceeds_max_text(db->max_text, text, err))
    {
        set_err(errptr, err);
        db->st_put_fail.fetch_add(1, std::memory_order_relaxed);
        return UINT64_MAX;
    }

    std::lock_guard<std::mutex> lock(db->mu);

    if (!db->index.reserve(1, err))
    {
        set_err(errptr, err);
        db->st_put_fail.fetch_add(1, std::memory_order_relaxed);
        return UINT64_MAX;
    }

    // Compute expected row id before writing
    uint64_t expected_id = db->vectors.n_rows();

    // Step 1: Write WAL entry (durability point)
    int64_t wal_offset = db->wal.append_pending(embedding, dim, text, timestamp, expected_id, err);
    if (wal_offset < 0)
    {
        set_err(errptr, err);
        db->st_put_fail.fetch_add(1, std::memory_order_relaxed);
        return UINT64_MAX;
    }

    // Step 2: Write to vector storage
    uint64_t vid = db->vectors.append(embedding, dim, err);
    if (vid == UINT64_MAX)
    {
        set_err(errptr, err);
        db->st_put_fail.fetch_add(1, std::memory_order_relaxed);
        return UINT64_MAX;
    }

    // Step 3: Write to metadata storage
    uint64_t mid = db->meta.append(text, timestamp, err);
    if (mid == UINT64_MAX)
    {
        // Metadata write failed - entry remains in WAL for replay on recovery
        set_err(errptr, err);
        db->st_put_fail.fetch_add(1, std::memory_order_relaxed);
        return UINT64_MAX;
    }

    // Step 4: Write to HNSW index
    if (!db->index.add(vid, embedding, err))
    {
        // Index write failed - entry remains in WAL for replay on recovery
        set_err(errptr, err);
        db->st_put_fail.fetch_add(1, std::memory_order_relaxed);
        return UINT64_MAX;
    }

    // Step 5: Mark WAL entry as committed
    if (!db->wal.mark_committed(wal_offset, err))
    {
        // Non-fatal: entry will be replayed on next open if needed
        // Log but don't fail the operation
    }

    db->st_put_ok.fetch_add(1, std::memory_order_relaxed);
    return vid;
}

int logosdb_put_batch(logosdb_t* db,
                      const float* embeddings,
                      int n,
                      int dim,
                      const char* const* texts,
                      const char* const* timestamps,
                      uint64_t* out_ids,
                      char** errptr)
{
    if (!db || !embeddings || !out_ids)
    {
        set_err(errptr, "null db, embeddings, or out_ids");
        if (db)
            db->st_put_batch_fail.fetch_add(1, std::memory_order_relaxed);
        return -1;
    }
    if (n <= 0)
    {
        return 0;  // Empty batch is a no-op success
    }
    if (dim != db->dim)
    {
        set_err(errptr, "dimension mismatch");
        db->st_put_batch_fail.fetch_add(1, std::memory_order_relaxed);
        return -1;
    }

    // Chunk size bounds: one chunk owns one WAL fsync, one vector append, one
    // metadata append, n HNSW inserts, then one commit-stamp fsync. Larger
    // chunks amortise fsync overhead; smaller chunks bound peak RSS. Override
    // via LOGOSDB_BATCH_CHUNK_SIZE for benchmarking.
    int chunk = 1024;
    if (const char* env = std::getenv("LOGOSDB_BATCH_CHUNK_SIZE"))
    {
        int v = std::atoi(env);
        if (v > 0)
            chunk = v;
    }
    if (chunk > n)
        chunk = n;

    if (db->max_text > 0 && texts)
    {
        for (int i = 0; i < n; ++i)
        {
            std::string terr;
            if (text_exceeds_max_text(db->max_text, texts[i], terr))
            {
                set_err(errptr, terr);
                db->st_put_batch_fail.fetch_add(1, std::memory_order_relaxed);
                return -1;
            }
        }
    }

    std::lock_guard<std::mutex> lock(db->mu);
    std::string err;
    std::vector<int64_t> wal_offsets;
    wal_offsets.reserve(static_cast<size_t>(chunk));

    int processed = 0;
    while (processed < n)
    {
        int this_chunk = std::min(chunk, n - processed);
        uint64_t start_expected_id = db->vectors.n_rows();

        if (!db->index.reserve(static_cast<size_t>(this_chunk), err))
        {
            set_err(errptr, err);
            db->st_put_batch_fail.fetch_add(1, std::memory_order_relaxed);
            return -1;
        }

        // 1. WAL: append `this_chunk` pending entries (single fsync).
        const float* chunk_vecs =
            embeddings + static_cast<size_t>(processed) * static_cast<size_t>(dim);
        const char* const* chunk_texts = texts ? texts + processed : nullptr;
        const char* const* chunk_ts = timestamps ? timestamps + processed : nullptr;
        wal_offsets.clear();
        if (db->wal.append_pending_batch(chunk_vecs,
                                         this_chunk,
                                         dim,
                                         chunk_texts,
                                         chunk_ts,
                                         start_expected_id,
                                         wal_offsets,
                                         err) != 0)
        {
            set_err(errptr, err);
            db->st_put_batch_fail.fetch_add(1, std::memory_order_relaxed);
            return -1;
        }

        // 2. Vector storage: single bulk append for the chunk.
        uint64_t vid = db->vectors.append_batch(chunk_vecs, this_chunk, dim, err);
        if (vid == UINT64_MAX)
        {
            set_err(errptr, err);
            db->st_put_batch_fail.fetch_add(1, std::memory_order_relaxed);
            return -1;
        }
        if (vid != start_expected_id)
        {
            set_err(errptr, "put_batch: vector id drift after WAL");
            db->st_put_batch_fail.fetch_add(1, std::memory_order_relaxed);
            return -1;
        }

        // 3. Metadata: single bulk append for the chunk.
        uint64_t mid = db->meta.append_batch(chunk_texts, chunk_ts, this_chunk, err);
        if (mid == UINT64_MAX)
        {
            // Vectors are durable; entries still live as PENDING in the WAL and
            // will be replayed on next open. Surface the error.
            set_err(errptr, err);
            db->st_put_batch_fail.fetch_add(1, std::memory_order_relaxed);
            return -1;
        }

        // 4. HNSW: per-row add (no public bulk API in hnswlib).
        size_t stride = static_cast<size_t>(dim) * sizeof(float);
        const float* vec = chunk_vecs;
        for (int i = 0; i < this_chunk; ++i)
        {
            if (!db->index.add(vid + static_cast<uint64_t>(i), vec, err))
            {
                set_err(errptr, err);
                db->st_put_batch_fail.fetch_add(1, std::memory_order_relaxed);
                return -1;
            }
            vec = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(vec) + stride);
        }

        // 5. WAL: stamp the chunk committed (single fsync).
        if (!db->wal.mark_committed_batch(wal_offsets, err))
        {
            // Non-fatal: entries remain PENDING but replay will recover them.
            // We still surface the partial-durability error to the caller.
            set_err(errptr, err);
            db->st_put_batch_fail.fetch_add(1, std::memory_order_relaxed);
            return -1;
        }

        for (int i = 0; i < this_chunk; ++i)
        {
            out_ids[processed + i] = vid + static_cast<uint64_t>(i);
        }
        processed += this_chunk;
    }

    db->st_put_batch_ok.fetch_add(1, std::memory_order_relaxed);
    return 0;
}

/* ── Delete / Update ───────────────────────────────────────────────── */

int logosdb_delete(logosdb_t* db, uint64_t id, char** errptr)
{
    if (!db)
    {
        set_err(errptr, "null db");
        return -1;
    }

    std::lock_guard<std::mutex> lock(db->mu);
    std::string err;

    if (id >= db->vectors.n_rows())
    {
        set_err(errptr, "delete: id out of range");
        db->st_delete_fail.fetch_add(1, std::memory_order_relaxed);
        return -1;
    }
    if (db->meta.is_deleted(id))
    {
        set_err(errptr, "delete: id already deleted");
        db->st_delete_fail.fetch_add(1, std::memory_order_relaxed);
        return -1;
    }

    // Mark in the index first. If hnswlib rejects (e.g. label missing because
    // the row was never indexed), bail out before touching the metadata log.
    if (!db->index.mark_deleted(id, err))
    {
        set_err(errptr, err);
        db->st_delete_fail.fetch_add(1, std::memory_order_relaxed);
        return -1;
    }

    if (!db->meta.mark_deleted(id, err))
    {
        // Index is now marked but metadata failed. Best-effort rollback so
        // the two stores don't diverge.
        std::string ignore;
        (void)ignore;
        set_err(errptr, err);
        db->st_delete_fail.fetch_add(1, std::memory_order_relaxed);
        return -1;
    }
    if (db->keys.exists())
    {
        std::string key_err;
        (void)db->keys.erase_id(id, key_err);
    }
    db->st_delete_ok.fetch_add(1, std::memory_order_relaxed);
    return 0;
}

uint64_t logosdb_update(logosdb_t* db,
                        uint64_t id,
                        const float* embedding,
                        int dim,
                        const char* text,
                        const char* timestamp,
                        char** errptr)
{
    if (!db || !embedding)
    {
        set_err(errptr, "null db or embedding");
        if (db)
            db->st_update_fail.fetch_add(1, std::memory_order_relaxed);
        return UINT64_MAX;
    }
    if (dim != db->dim)
    {
        set_err(errptr, "dimension mismatch");
        db->st_update_fail.fetch_add(1, std::memory_order_relaxed);
        return UINT64_MAX;
    }

    std::lock_guard<std::mutex> lock(db->mu);
    std::string err;

    if (id >= db->vectors.n_rows())
    {
        set_err(errptr, "update: id out of range");
        db->st_update_fail.fetch_add(1, std::memory_order_relaxed);
        return UINT64_MAX;
    }
    if (db->meta.is_deleted(id))
    {
        set_err(errptr, "update: id already deleted");
        db->st_update_fail.fetch_add(1, std::memory_order_relaxed);
        return UINT64_MAX;
    }

    if (text_exceeds_max_text(db->max_text, text, err))
    {
        set_err(errptr, err);
        db->st_update_fail.fetch_add(1, std::memory_order_relaxed);
        return UINT64_MAX;
    }

    if (!db->index.reserve(1, err))
    {
        set_err(errptr, err);
        db->st_update_fail.fetch_add(1, std::memory_order_relaxed);
        return UINT64_MAX;
    }

    // Mark the old row deleted, then append a fresh row. The two operations
    // share the write mutex, so no reader sees an intermediate state.
    if (!db->index.mark_deleted(id, err))
    {
        set_err(errptr, err);
        db->st_update_fail.fetch_add(1, std::memory_order_relaxed);
        return UINT64_MAX;
    }
    if (!db->meta.mark_deleted(id, err))
    {
        set_err(errptr, err);
        db->st_update_fail.fetch_add(1, std::memory_order_relaxed);
        return UINT64_MAX;
    }

    uint64_t vid = db->vectors.append(embedding, dim, err);
    if (vid == UINT64_MAX)
    {
        set_err(errptr, err);
        db->st_update_fail.fetch_add(1, std::memory_order_relaxed);
        return UINT64_MAX;
    }

    uint64_t mid = db->meta.append(text, timestamp, err);
    if (mid == UINT64_MAX)
    {
        set_err(errptr, err);
        db->st_update_fail.fetch_add(1, std::memory_order_relaxed);
        return UINT64_MAX;
    }

    if (!db->index.add(vid, embedding, err))
    {
        set_err(errptr, err);
        db->st_update_fail.fetch_add(1, std::memory_order_relaxed);
        return UINT64_MAX;
    }
    db->st_update_ok.fetch_add(1, std::memory_order_relaxed);
    return vid;
}

static int replace_locked(logosdb_t* db,
                          uint64_t id,
                          const float* embedding,
                          int dim,
                          const char* text,
                          const char* timestamp,
                          std::string& err)
{
    if (id >= db->vectors.n_rows())
    {
        err = "replace: id out of range";
        return -1;
    }
    if (db->meta.is_deleted(id) || db->index.is_deleted(id))
    {
        err = "replace: id is deleted";
        return -1;
    }
    if (text && text_exceeds_max_text(db->max_text, text, err))
    {
        return -1;
    }

    const MetaRow* existing = db->meta.row(id);
    const std::string resolved_text = text ? std::string(text) : (existing ? existing->text : "");
    const std::string resolved_ts =
        timestamp ? std::string(timestamp) : (existing ? existing->timestamp : "");

    int64_t wal_offset = db->wal.append_pending_replace(
        embedding, dim, resolved_text.c_str(), resolved_ts.c_str(), id, err);
    if (wal_offset < 0)
        return -1;

    if (!db->vectors.overwrite(id, embedding, dim, err))
        return -1;

    if (!db->meta.replace(id, resolved_text.c_str(), resolved_ts.c_str(), err))
        return -1;

    if (!db->index.replace(id, embedding, err))
        return -1;

    if (!db->wal.mark_committed(wal_offset, err))
        return -1;

    return 0;
}

int logosdb_replace(logosdb_t* db,
                    uint64_t id,
                    const float* embedding,
                    int dim,
                    const char* text,
                    const char* timestamp,
                    char** errptr)
{
    if (!db || !embedding)
    {
        set_err(errptr, "null db or embedding");
        return -1;
    }
    if (dim != db->dim)
    {
        set_err(errptr, "dimension mismatch");
        return -1;
    }
    for (int i = 0; i < dim; ++i)
    {
        if (!std::isfinite(embedding[i]))
        {
            set_err(errptr, "embedding contains non-finite values");
            return -1;
        }
    }

    std::lock_guard<std::mutex> lock(db->mu);
    std::string err;
    if (replace_locked(db, id, embedding, dim, text, timestamp, err) != 0)
    {
        set_err(errptr, err);
        return -1;
    }
    return 0;
}

/* ── Experimental: external string keys (#143) ─────────────────────── */

static bool validate_external_key(const char* key, std::string& err)
{
    if (!key || key[0] == '\0')
    {
        err = "key must be non-empty";
        return false;
    }
    size_t len = std::strlen(key);
    if (len > KEY_STORE_MAX_KEY_BYTES)
    {
        err = "key exceeds maximum length (1024 bytes)";
        return false;
    }
    return true;
}

uint64_t logosdb_upsert_by_key(logosdb_t* db,
                               const char* key,
                               const float* embedding,
                               int dim,
                               const char* text,
                               const char* timestamp,
                               char** errptr)
{
    if (!db || !embedding)
    {
        set_err(errptr, "null db or embedding");
        return UINT64_MAX;
    }
    std::string err;
    if (!validate_external_key(key, err))
    {
        set_err(errptr, err);
        return UINT64_MAX;
    }
    if (dim != db->dim)
    {
        set_err(errptr, "dimension mismatch");
        return UINT64_MAX;
    }
    for (int i = 0; i < dim; ++i)
    {
        if (!std::isfinite(embedding[i]))
        {
            set_err(errptr, "embedding contains non-finite values");
            return UINT64_MAX;
        }
    }

    std::lock_guard<std::mutex> lock(db->mu);
    if (text_exceeds_max_text(db->max_text, text, err))
    {
        set_err(errptr, err);
        return UINT64_MAX;
    }

    uint64_t existing_id = 0;
    if (db->keys.find(key, existing_id) && existing_id < db->vectors.n_rows() &&
        !db->meta.is_deleted(existing_id) && !db->index.is_deleted(existing_id))
    {
        const char* t = text ? text : "";
        const char* ts = timestamp ? timestamp : "";
        if (replace_locked(db, existing_id, embedding, dim, t, ts, err) != 0)
        {
            set_err(errptr, err);
            return UINT64_MAX;
        }
        return existing_id;
    }

    if (!db->index.reserve(1, err))
    {
        set_err(errptr, err);
        return UINT64_MAX;
    }

    uint64_t expected_id = db->vectors.n_rows();
    int64_t wal_offset = db->wal.append_pending(embedding, dim, text, timestamp, expected_id, err);
    if (wal_offset < 0)
    {
        set_err(errptr, "wal: " + err);
        return UINT64_MAX;
    }

    uint64_t vid = db->vectors.append(embedding, dim, err);
    if (vid == UINT64_MAX)
    {
        set_err(errptr, err);
        return UINT64_MAX;
    }

    uint64_t mid = db->meta.append(text, timestamp, err);
    if (mid == UINT64_MAX)
    {
        set_err(errptr, err);
        return UINT64_MAX;
    }

    if (!db->index.add(vid, embedding, err))
    {
        set_err(errptr, err);
        return UINT64_MAX;
    }

    if (!db->wal.mark_committed(wal_offset, err))
    {
        set_err(errptr, "wal commit: " + err);
        return UINT64_MAX;
    }

    if (!db->keys.set(key, vid, err))
    {
        set_err(errptr, err);
        return UINT64_MAX;
    }

    db->st_put_ok.fetch_add(1, std::memory_order_relaxed);
    return vid;
}

int logosdb_get_id_by_key(logosdb_t* db, const char* key, uint64_t* out_id, char** errptr)
{
    if (!db || !out_id)
    {
        set_err(errptr, "null db or out_id");
        return -1;
    }
    std::string err;
    if (!validate_external_key(key, err))
    {
        set_err(errptr, err);
        return -1;
    }

    std::lock_guard<std::mutex> lock(db->mu);
    uint64_t id = 0;
    if (!db->keys.find(key, id))
        return 0;
    if (id >= db->vectors.n_rows() || db->meta.is_deleted(id) || db->index.is_deleted(id))
        return 0;
    *out_id = id;
    return 1;
}

logosdb_row_t* logosdb_get_by_key(logosdb_t* db, const char* key, char** errptr)
{
    uint64_t id = 0;
    int found = logosdb_get_id_by_key(db, key, &id, errptr);
    if (found < 0)
        return nullptr;
    if (found == 0)
    {
        set_err(errptr, "get_by_key: key not found");
        return nullptr;
    }
    return logosdb_get(db, id, errptr);
}

int logosdb_delete_by_key(logosdb_t* db, const char* key, char** errptr)
{
    if (!db)
    {
        set_err(errptr, "null db");
        return -1;
    }
    std::string err;
    if (!validate_external_key(key, err))
    {
        set_err(errptr, err);
        return -1;
    }

    std::lock_guard<std::mutex> lock(db->mu);
    uint64_t id = 0;
    if (!db->keys.find(key, id))
    {
        set_err(errptr, "delete_by_key: key not found");
        return -1;
    }
    if (id >= db->vectors.n_rows() || db->meta.is_deleted(id))
    {
        (void)db->keys.erase_key(key, err);
        set_err(errptr, "delete_by_key: key not found");
        return -1;
    }
    if (!db->index.mark_deleted(id, err))
    {
        set_err(errptr, err);
        return -1;
    }
    if (!db->meta.mark_deleted(id, err))
    {
        set_err(errptr, err);
        return -1;
    }
    if (!db->keys.erase_key(key, err))
    {
        set_err(errptr, err);
        return -1;
    }
    db->st_delete_ok.fetch_add(1, std::memory_order_relaxed);
    return 0;
}

/* ── Experimental: optional payload.bin (#171) ─────────────────────── */

int logosdb_set_payload(logosdb_t* db, uint64_t id, const logosdb_payload_t* payload, char** errptr)
{
    if (!db || !payload)
    {
        set_err(errptr, "null db or payload");
        return -1;
    }
    std::lock_guard<std::mutex> lock(db->mu);
    if (id >= db->vectors.n_rows())
    {
        set_err(errptr, "set_payload: id out of range");
        return -1;
    }
    if (db->meta.is_deleted(id) || db->index.is_deleted(id))
    {
        set_err(errptr, "set_payload: id is deleted");
        return -1;
    }
    std::string err;
    if (!db->payloads.set(id, *payload, err))
    {
        set_err(errptr, err);
        return -1;
    }
    return 0;
}

int logosdb_set_payload_batch(
    logosdb_t* db, const uint64_t* ids, const logosdb_payload_t* payloads, size_t n, char** errptr)
{
    if (!db)
    {
        set_err(errptr, "null db");
        return -1;
    }
    if (n == 0)
        return 0;
    if (!ids || !payloads)
    {
        set_err(errptr, "null ids or payloads");
        return -1;
    }
    std::lock_guard<std::mutex> lock(db->mu);
    const uint64_t n_rows = db->vectors.n_rows();
    for (size_t i = 0; i < n; ++i)
    {
        if (ids[i] >= n_rows)
        {
            set_err(errptr, "set_payload_batch: id out of range");
            return -1;
        }
        if (db->meta.is_deleted(ids[i]) || db->index.is_deleted(ids[i]))
        {
            set_err(errptr, "set_payload_batch: id is deleted");
            return -1;
        }
    }
    std::string err;
    if (!db->payloads.set_batch(ids, payloads, n, err))
    {
        set_err(errptr, err);
        return -1;
    }
    return 0;
}

int logosdb_get_payload(logosdb_t* db, uint64_t id, logosdb_payload_t* out, char** errptr)
{
    if (!db || !out)
    {
        set_err(errptr, "null db or out");
        return -1;
    }
    std::lock_guard<std::mutex> lock(db->mu);
    if (id >= db->vectors.n_rows())
    {
        set_err(errptr, "get_payload: id out of range");
        return -1;
    }
    if (db->meta.is_deleted(id) || db->index.is_deleted(id))
    {
        set_err(errptr, "get_payload: id is deleted");
        return -1;
    }
    if (!db->payloads.exists())
        return 0;
    const logosdb_payload_t* p = db->payloads.get_ptr(id);
    if (!p || !(p->flags & LOGOSDB_PAYLOAD_FLAG_PRESENT))
        return 0;
    *out = *p;
    return 1;
}

void logosdb_payload_filter_init(logosdb_payload_filter_t* f)
{
    if (!f)
        return;
    std::memset(f, 0, sizeof(*f));
}

/* ── Get by id (#122) ──────────────────────────────────────────────── */

logosdb_row_t* logosdb_get(logosdb_t* db, uint64_t id, char** errptr)
{
    if (!db)
    {
        set_err(errptr, "null db");
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(db->mu);

    if (id >= db->vectors.n_rows())
    {
        set_err(errptr, "get: id out of range");
        return nullptr;
    }
    if (db->meta.is_deleted(id))
    {
        set_err(errptr, "get: id deleted");
        return nullptr;
    }

    auto* r = new logosdb_row_t();
    r->id = id;
    r->dim = db->dim;
    r->embedding.resize(static_cast<size_t>(db->dim));
    db->vectors.row_to_float32(id, r->embedding.data());

    auto* m = db->meta.row(id);
    if (m)
    {
        r->text = m->text;
        r->timestamp = m->timestamp;
    }
    return r;
}

uint64_t logosdb_row_id(const logosdb_row_t* r)
{
    return r ? r->id : UINT64_MAX;
}

int logosdb_row_dim(const logosdb_row_t* r)
{
    return r ? r->dim : 0;
}

const float* logosdb_row_embedding(const logosdb_row_t* r)
{
    return (r && !r->embedding.empty()) ? r->embedding.data() : nullptr;
}

const char* logosdb_row_text(const logosdb_row_t* r)
{
    if (!r || r->text.empty())
        return nullptr;
    return r->text.c_str();
}

const char* logosdb_row_timestamp(const logosdb_row_t* r)
{
    if (!r || r->timestamp.empty())
        return nullptr;
    return r->timestamp.c_str();
}

void logosdb_row_free(logosdb_row_t* r)
{
    delete r;
}

/* ── Search ────────────────────────────────────────────────────────── */

static bool
resolve_effective_ef(const logosdb_t* db, const logosdb_id_filter_t* f, int* out_ef, char** errptr)
{
    int ef = db ? db->ef_search : 1600;
    if (f && f->ef_search != 0)
        ef = f->ef_search;
    if (!ef_in_capped_range(ef))
    {
        set_err(errptr, k_ef_search_range_err);
        return false;
    }
    *out_ef = ef;
    return true;
}

struct ScopedQueryEf
{
    logosdb_t* db;
    int restore_ef;
    ScopedQueryEf(logosdb_t* database, int effective_ef)
        : db(database),
          restore_ef(database->ef_search)
    {
        db->index.set_ef(effective_ef);
    }
    ~ScopedQueryEf() { db->index.set_ef(restore_ef); }
};

int logosdb_set_ef_search(logosdb_t* db, int ef, char** errptr)
{
    if (!db)
    {
        set_err(errptr, "null db");
        return -1;
    }
    if (!ef_in_capped_range(ef))
    {
        set_err(errptr, k_ef_search_range_err);
        return -1;
    }
    std::lock_guard<std::mutex> lock(db->mu);
    db->ef_search = ef;
    db->index.set_ef(ef);
    return 0;
}

logosdb_search_result_t*
logosdb_search(logosdb_t* db, const float* query, int dim, int top_k, char** errptr)
{
    if (!db || !query)
    {
        set_err(errptr, "null db or query");
        if (db)
            db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    if (dim != db->dim)
    {
        set_err(errptr, "dimension mismatch in search");
        db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    if (top_k <= 0)
    {
        set_err(errptr, "top_k must be > 0");
        db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(db->mu);
    ScopedQueryEf ef_guard(db, db->ef_search);
    std::string err;
    auto raw = db->index.search(query, top_k, err);
    if (!err.empty())
    {
        set_err(errptr, err);
        db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }

    auto* r = new logosdb_search_result_t();
    r->hits.reserve(raw.size());
    for (auto& [label, score] : raw)
    {
        logosdb_search_result_t::Hit h;
        h.id = label;
        h.score = score;
        auto* m = db->meta.row(label);
        if (m)
        {
            h.text = m->text;
            h.timestamp = m->timestamp;
        }
        r->hits.push_back(std::move(h));
    }
    db->st_search_ok.fetch_add(1, std::memory_order_relaxed);
    return r;
}

logosdb_search_result_t* logosdb_search_ts_range_ex(logosdb_t* db,
                                                    const float* query,
                                                    int dim,
                                                    int top_k,
                                                    const char* ts_from_iso8601,
                                                    const char* ts_to_iso8601,
                                                    int candidate_k,
                                                    int skip_empty_ts,
                                                    char** errptr)
{
    if (!db || !query)
    {
        set_err(errptr, "null db or query");
        if (db)
            db->st_search_ts_fail.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    if (dim != db->dim)
    {
        set_err(errptr, "dimension mismatch in search");
        db->st_search_ts_fail.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    if (top_k <= 0)
    {
        set_err(errptr, "top_k must be > 0");
        db->st_search_ts_fail.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    if (candidate_k > LOGOSDB_CANDIDATE_K_MAX)
    {
        set_err(errptr, "candidate_k exceeds LOGOSDB_CANDIDATE_K_MAX");
        db->st_search_ts_fail.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    if (candidate_k < top_k)
    {
        candidate_k = top_k;  // Ensure we fetch at least top_k candidates
    }

    std::lock_guard<std::mutex> lock(db->mu);
    ScopedQueryEf ef_guard(db, db->ef_search);
    std::string err;
    // Fetch more candidates than needed to allow for filtering
    auto raw = db->index.search(query, candidate_k, err);
    if (!err.empty())
    {
        set_err(errptr, err);
        db->st_search_ts_fail.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }

    auto* r = new logosdb_search_result_t();
    r->hits.reserve(top_k);

    for (auto& [label, score] : raw)
    {
        // Check if we've collected enough results
        if ((int)r->hits.size() >= top_k)
            break;

        // Get metadata for this row
        auto* m = db->meta.row(label);
        if (!m)
            continue;

        if (skip_empty_ts && m->timestamp.empty())
            continue;

        // Apply timestamp filter
        if (ts_from_iso8601 && !m->timestamp.empty())
        {
            if (m->timestamp < ts_from_iso8601)
                continue;  // Before start
        }
        if (ts_to_iso8601 && !m->timestamp.empty())
        {
            if (m->timestamp > ts_to_iso8601)
                continue;  // After end
        }

        // This result passes the filter
        logosdb_search_result_t::Hit h;
        h.id = label;
        h.score = score;
        h.text = m->text;
        h.timestamp = m->timestamp;
        r->hits.push_back(std::move(h));
    }

    db->st_search_ts_ok.fetch_add(1, std::memory_order_relaxed);
    return r;
}

logosdb_search_result_t* logosdb_search_ts_range(logosdb_t* db,
                                                 const float* query,
                                                 int dim,
                                                 int top_k,
                                                 const char* ts_from_iso8601,
                                                 const char* ts_to_iso8601,
                                                 int candidate_k,
                                                 char** errptr)
{
    return logosdb_search_ts_range_ex(
        db, query, dim, top_k, ts_from_iso8601, ts_to_iso8601, candidate_k, 0, errptr);
}

size_t logosdb_index_capacity(const logosdb_t* db)
{
    if (!db)
        return 0;
    return db->index.max_elements();
}

void logosdb_id_filter_init(logosdb_id_filter_t* f)
{
    if (!f)
        return;
    std::memset(f, 0, sizeof(*f));
    f->min_score = std::numeric_limits<float>::quiet_NaN();
}

static bool filter_query_finite(const float* query, int dim)
{
    for (int i = 0; i < dim; ++i)
    {
        if (!std::isfinite(query[i]))
            return false;
    }
    return true;
}

static bool validate_id_filter(logosdb_t* db, const logosdb_id_filter_t* f, char** errptr)
{
    if (!f)
        return true;
    size_t nrows = db->vectors.n_rows();
    if (!f->allow && f->n_allow > 0)
    {
        set_err(errptr, "allow is NULL but n_allow > 0");
        return false;
    }
    if (!f->deny && f->n_deny > 0)
    {
        set_err(errptr, "deny is NULL but n_deny > 0");
        return false;
    }
    for (size_t i = 0; i < f->n_allow; ++i)
    {
        if (f->allow[i] >= nrows)
        {
            set_err(errptr, "allow id out of range");
            return false;
        }
    }
    for (size_t i = 0; i < f->n_deny; ++i)
    {
        if (f->deny[i] >= nrows)
        {
            set_err(errptr, "deny id out of range");
            return false;
        }
    }
    return true;
}

static bool hit_passes_ts(const logosdb_search_result_t::Hit& h, const logosdb_id_filter_t* f)
{
    if (!f)
        return true;
    if (f->skip_empty_ts != 0 && h.timestamp.empty())
        return false;
    if (f->ts_from && !h.timestamp.empty() && h.timestamp < f->ts_from)
        return false;
    if (f->ts_to && !h.timestamp.empty() && h.timestamp > f->ts_to)
        return false;
    return true;
}

static bool hit_passes_min_score(float score, const logosdb_id_filter_t* f)
{
    if (!f)
        return true;
    if (std::isnan(f->min_score))
        return true;
    return score >= f->min_score;
}

struct AllowBitmap
{
    std::vector<uint8_t> bytes;
    size_t nbits = 0;

    void resize_bits(size_t bits)
    {
        nbits = bits;
        bytes.assign((bits + 7) / 8, 0);
    }
    void set(size_t id)
    {
        if (id >= nbits)
            return;
        bytes[id >> 3] |= static_cast<uint8_t>(1u << (id & 7u));
    }
    void clear(size_t id)
    {
        if (id >= nbits)
            return;
        bytes[id >> 3] &= static_cast<uint8_t>(~(1u << (id & 7u)));
    }
    bool test(size_t id) const
    {
        if (id >= nbits)
            return false;
        return (bytes[id >> 3] & static_cast<uint8_t>(1u << (id & 7u))) != 0;
    }
    size_t count_set() const
    {
        size_t c = 0;
        for (size_t i = 0; i < nbits; ++i)
            if (test(i))
                ++c;
        return c;
    }
};

static bool bitmap_pred(uint64_t label, void* ctx)
{
    auto* b = static_cast<const AllowBitmap*>(ctx);
    return b->test(static_cast<size_t>(label));
}

static float
score_indexed_vector(logosdb_t* db, const float* query, int dim, uint64_t label, std::string& err)
{
    std::vector<float> vec(static_cast<size_t>(dim));
    if (!db->index.get_vector_by_label(label, vec.data(), dim, err))
        return std::numeric_limits<float>::quiet_NaN();

    std::vector<float> qnorm;
    const float* q = query;
    if (db->distance == LOGOSDB_DIST_COSINE)
    {
        qnorm.assign(query, query + dim);
        if (logosdb_l2_normalize(qnorm.data(), dim) != 0)
            return std::numeric_limits<float>::quiet_NaN();
        q = qnorm.data();
    }

    if (db->distance == LOGOSDB_DIST_L2)
    {
        float dist = 0.f;
        for (int i = 0; i < dim; ++i)
        {
            float d = q[i] - vec[i];
            dist += d * d;
        }
        dist = std::sqrt(dist);
        return 1.f / (1.f + dist);
    }

    float ip = 0.f;
    for (int i = 0; i < dim; ++i)
        ip += q[i] * vec[i];
    return ip;
}

static bool id_is_denied(const logosdb_id_filter_t* f, uint64_t id)
{
    if (!f || !f->deny)
        return false;
    for (size_t i = 0; i < f->n_deny; ++i)
    {
        if (f->deny[i] == id)
            return true;
    }
    return false;
}

static bool id_is_live(logosdb_t* db, size_t id)
{
    return !db->meta.is_deleted(id) && !db->index.is_deleted(id);
}

static void build_allow_bitmap(logosdb_t* db,
                               const logosdb_id_filter_t* f,
                               AllowBitmap& bmp,
                               bool& explicit_allow)
{
    const size_t nrows = db->vectors.n_rows();
    const size_t nbits = db->index.max_elements();
    bmp.resize_bits(nbits);
    explicit_allow = false;

    if (f && f->allow && f->n_allow > 0)
    {
        explicit_allow = true;
        for (size_t i = 0; i < f->n_allow; ++i)
            bmp.set(static_cast<size_t>(f->allow[i]));
        if (f->deny)
        {
            for (size_t i = 0; i < f->n_deny; ++i)
                bmp.clear(static_cast<size_t>(f->deny[i]));
        }
        for (size_t i = 0; i < f->n_allow; ++i)
        {
            const size_t id = static_cast<size_t>(f->allow[i]);
            if (db->meta.is_deleted(id) || db->index.is_deleted(id))
                bmp.clear(id);
        }
    }
    else
    {
        for (size_t id = 0; id < nrows; ++id)
            bmp.set(id);
        if (f && f->deny)
        {
            for (size_t i = 0; i < f->n_deny; ++i)
                bmp.clear(static_cast<size_t>(f->deny[i]));
        }
        for (size_t id = 0; id < nrows; ++id)
        {
            if (db->meta.is_deleted(id) || db->index.is_deleted(id))
                bmp.clear(id);
        }
    }
}

static bool use_exact_scan(const logosdb_id_filter_t* f, int dim)
{
    if (!f || !f->allow || f->n_allow == 0)
        return false;
    if (f->n_allow <= LOGOSDB_EXACT_SCAN_MAX_IDS)
        return true;
    const uint64_t bytes = static_cast<uint64_t>(f->n_allow) * static_cast<uint64_t>(dim) * 4u;
    return bytes <= LOGOSDB_EXACT_SCAN_MAX_BYTES;
}

static std::vector<std::pair<uint64_t, float>> exact_scan_filtered(logosdb_t* db,
                                                                   const float* query,
                                                                   int dim,
                                                                   int top_k,
                                                                   const logosdb_id_filter_t* f,
                                                                   std::string& err)
{
    std::vector<std::pair<uint64_t, float>> out;
    std::vector<std::pair<uint64_t, float>> scored;
    scored.reserve(f->n_allow);
    for (size_t i = 0; i < f->n_allow; ++i)
    {
        const uint64_t id = f->allow[i];
        if (id_is_denied(f, id))
            continue;
        if (!id_is_live(db, static_cast<size_t>(id)))
            continue;
        float sc = score_indexed_vector(db, query, dim, id, err);
        if (!err.empty())
            return {};
        scored.push_back({id, sc});
    }
    std::sort(scored.begin(),
              scored.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    for (auto& p : scored)
    {
        if ((int)out.size() >= top_k)
            break;
        auto* m = db->meta.row(p.first);
        logosdb_search_result_t::Hit h;
        h.id = p.first;
        h.score = p.second;
        if (m)
        {
            h.text = m->text;
            h.timestamp = m->timestamp;
        }
        if (!hit_passes_ts(h, f) || !hit_passes_min_score(p.second, f))
            continue;
        out.push_back(p);
    }
    return out;
}

static std::vector<std::pair<uint64_t, float>>
search_filtered_locked(logosdb_t* db,
                       const float* query,
                       int dim,
                       int top_k,
                       const logosdb_id_filter_t* f,
                       std::string& err,
                       const AllowBitmap* prepared = nullptr)
{
    std::vector<std::pair<uint64_t, float>> out;

    if (use_exact_scan(f, dim))
        return exact_scan_filtered(db, query, dim, top_k, f, err);

    AllowBitmap local_bmp;
    const AllowBitmap* bmp = prepared;
    if (!bmp)
    {
        bool explicit_allow = false;
        build_allow_bitmap(db, f, local_bmp, explicit_allow);
        if (local_bmp.count_set() == 0)
            return out;
        bmp = &local_bmp;
    }

    auto raw = db->index.search(
        query, top_k, err, bitmap_pred, const_cast<void*>(static_cast<const void*>(bmp)));
    if (!err.empty())
        return {};
    for (auto& p : raw)
    {
        if ((int)out.size() >= top_k)
            break;
        auto* m = db->meta.row(p.first);
        logosdb_search_result_t::Hit h;
        h.id = p.first;
        h.score = p.second;
        if (m)
        {
            h.text = m->text;
            h.timestamp = m->timestamp;
        }
        if (!hit_passes_ts(h, f) || !hit_passes_min_score(p.second, f))
            continue;
        out.push_back(p);
    }
    return out;
}

logosdb_search_result_t* logosdb_search_filtered(logosdb_t* db,
                                                 const float* query,
                                                 int dim,
                                                 int top_k,
                                                 const logosdb_id_filter_t* f,
                                                 char** errptr)
{
    if (!db || !query)
    {
        set_err(errptr, "null db or query");
        if (db)
            db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    if (dim != db->dim)
    {
        set_err(errptr, "dimension mismatch in search");
        db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    if (top_k <= 0)
    {
        set_err(errptr, "top_k must be > 0");
        db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    if (top_k > LOGOSDB_FILTER_MAX_K)
    {
        set_err(errptr, "top_k exceeds LOGOSDB_FILTER_MAX_K");
        db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    if (!filter_query_finite(query, dim))
    {
        set_err(errptr, "query contains non-finite values");
        db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    if (!validate_id_filter(db, f, errptr))
    {
        db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    int effective_ef = 0;
    if (!resolve_effective_ef(db, f, &effective_ef, errptr))
    {
        db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(db->mu);
    ScopedQueryEf ef_guard(db, effective_ef);
    std::string err;
    auto raw = search_filtered_locked(db, query, dim, top_k, f, err);
    if (!err.empty())
    {
        set_err(errptr, err);
        db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }

    auto* r = new logosdb_search_result_t();
    r->hits.reserve(raw.size());
    for (auto& [label, score] : raw)
    {
        logosdb_search_result_t::Hit h;
        h.id = label;
        h.score = score;
        auto* m = db->meta.row(label);
        if (m)
        {
            h.text = m->text;
            h.timestamp = m->timestamp;
        }
        r->hits.push_back(std::move(h));
    }
    db->st_search_ok.fetch_add(1, std::memory_order_relaxed);
    return r;
}

struct PayloadPredCtx
{
    const PayloadStore* payloads;
    const MetadataStore* meta;
    const logosdb_payload_filter_t* filter;
};

static bool payload_pred(uint64_t label, void* ctx)
{
    const auto* c = static_cast<const PayloadPredCtx*>(ctx);
    if (c->meta->is_deleted(label))
        return false;
    const logosdb_payload_t* p = c->payloads->get_ptr(label);
    if (!p || !(p->flags & LOGOSDB_PAYLOAD_FLAG_PRESENT))
        return false;
    if (c->filter->has_label && p->label != c->filter->label)
        return false;
    if (c->filter->tag_bits_all &&
        (p->tag_bits & c->filter->tag_bits_all) != c->filter->tag_bits_all)
        return false;
    if (c->filter->tag_bits_any && (p->tag_bits & c->filter->tag_bits_any) == 0)
        return false;
    if (c->filter->tag_bits_none && (p->tag_bits & c->filter->tag_bits_none) != 0)
        return false;
    return true;
}

logosdb_search_result_t* logosdb_search_payload(logosdb_t* db,
                                                const float* query,
                                                int dim,
                                                int top_k,
                                                const logosdb_payload_filter_t* f,
                                                char** errptr)
{
    if (!db || !query)
    {
        set_err(errptr, "null db or query");
        if (db)
            db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    if (dim != db->dim)
    {
        set_err(errptr, "dimension mismatch in search");
        db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    if (top_k <= 0 || top_k > LOGOSDB_FILTER_MAX_K)
    {
        set_err(errptr, "top_k out of range");
        db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    if (!filter_query_finite(query, dim))
    {
        set_err(errptr, "query contains non-finite values");
        db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }

    const bool has_predicate = f && (f->has_label != 0 || f->tag_bits_all != 0 ||
                                     f->tag_bits_any != 0 || f->tag_bits_none != 0);

    int effective_ef = 0;
    if (f && f->ef_search != 0)
    {
        if (f->ef_search < 1 || f->ef_search > LOGOSDB_EF_SEARCH_MAX)
        {
            set_err(errptr, "ef_search out of range");
            db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        effective_ef = f->ef_search;
    }

    std::lock_guard<std::mutex> lock(db->mu);
    ScopedQueryEf ef_guard(db, effective_ef);

    auto* r = new logosdb_search_result_t();
    if (has_predicate && !db->payloads.exists())
    {
        // Absent payload.bin means no rows match a payload predicate; never fail.
        db->st_search_ok.fetch_add(1, std::memory_order_relaxed);
        return r;
    }

    std::string err;
    std::vector<std::pair<uint64_t, float>> raw;
    if (has_predicate)
    {
        PayloadPredCtx ctx{&db->payloads, &db->meta, f};
        raw = db->index.search(query, top_k, err, payload_pred, &ctx);
    }
    else
    {
        raw = db->index.search(query, top_k, err);
    }

    if (!err.empty())
    {
        delete r;
        set_err(errptr, err);
        db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }

    r->hits.reserve(raw.size());
    for (auto& [label, score] : raw)
    {
        logosdb_search_result_t::Hit h;
        h.id = label;
        h.score = score;
        auto* m = db->meta.row(label);
        if (m)
        {
            h.text = m->text;
            h.timestamp = m->timestamp;
        }
        r->hits.push_back(std::move(h));
    }
    db->st_search_ok.fetch_add(1, std::memory_order_relaxed);
    return r;
}

int logosdb_search_batch(logosdb_t* db,
                         const float* queries,
                         int n,
                         int dim,
                         int k,
                         const logosdb_id_filter_t* f,
                         uint64_t* out_ids,
                         float* out_scores,
                         char** errptr)
{
    if (!db || !queries || !out_ids || !out_scores)
    {
        set_err(errptr, "null argument");
        if (db)
            db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return -1;
    }
    if (dim != db->dim)
    {
        set_err(errptr, "dimension mismatch in search");
        db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return -1;
    }
    if (n < 0 || n > LOGOSDB_SEARCH_BATCH_MAX_N)
    {
        set_err(errptr, "batch n out of range");
        db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return -1;
    }
    if (k <= 0 || k > LOGOSDB_FILTER_MAX_K)
    {
        set_err(errptr, "k out of range");
        db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return -1;
    }
    if (!validate_id_filter(db, f, errptr))
    {
        db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return -1;
    }
    int effective_ef = 0;
    if (!resolve_effective_ef(db, f, &effective_ef, errptr))
    {
        db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
        return -1;
    }

    const float nan_pad = std::numeric_limits<float>::quiet_NaN();
    std::lock_guard<std::mutex> lock(db->mu);
    ScopedQueryEf ef_guard(db, effective_ef);
    AllowBitmap batch_bmp;
    bool batch_explicit_allow = false;
    const AllowBitmap* batch_prepared = nullptr;
    if (!use_exact_scan(f, dim))
    {
        build_allow_bitmap(db, f, batch_bmp, batch_explicit_allow);
        if (batch_bmp.count_set() == 0)
        {
            for (int qi = 0; qi < n; ++qi)
            {
                uint64_t* row_ids = out_ids + static_cast<size_t>(qi) * static_cast<size_t>(k);
                float* row_scores = out_scores + static_cast<size_t>(qi) * static_cast<size_t>(k);
                for (int w = 0; w < k; ++w)
                {
                    row_ids[w] = UINT64_MAX;
                    row_scores[w] = nan_pad;
                }
            }
            db->st_search_ok.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
        batch_prepared = &batch_bmp;
    }
    for (int qi = 0; qi < n; ++qi)
    {
        const float* q = queries + static_cast<size_t>(qi) * static_cast<size_t>(dim);
        if (!filter_query_finite(q, dim))
        {
            set_err(errptr, "query contains non-finite values");
            db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
            return -1;
        }
        std::string err;
        auto raw = search_filtered_locked(db, q, dim, k, f, err, batch_prepared);
        if (!err.empty())
        {
            set_err(errptr, err);
            db->st_search_fail.fetch_add(1, std::memory_order_relaxed);
            return -1;
        }
        uint64_t* row_ids = out_ids + static_cast<size_t>(qi) * static_cast<size_t>(k);
        float* row_scores = out_scores + static_cast<size_t>(qi) * static_cast<size_t>(k);
        int w = 0;
        for (; w < (int)raw.size() && w < k; ++w)
        {
            row_ids[w] = raw[static_cast<size_t>(w)].first;
            row_scores[w] = raw[static_cast<size_t>(w)].second;
        }
        for (; w < k; ++w)
        {
            row_ids[w] = UINT64_MAX;
            row_scores[w] = nan_pad;
        }
    }
    db->st_search_ok.fetch_add(1, std::memory_order_relaxed);
    return 0;
}

int logosdb_get_many(
    logosdb_t* db, const uint64_t* ids, size_t n, float* out, size_t out_cap, char** errptr)
{
    if (!db)
    {
        set_err(errptr, "null db");
        return -1;
    }
    if (n == 0)
        return 0;
    if (!ids || !out)
    {
        set_err(errptr, "null ids or out");
        return -1;
    }
    const size_t need = n * static_cast<size_t>(db->dim);
    if (out_cap < need)
    {
        set_err(errptr, "out buffer too small");
        return -1;
    }

    std::lock_guard<std::mutex> lock(db->mu);
    size_t nrows = db->vectors.n_rows();
    for (size_t i = 0; i < n; ++i)
    {
        uint64_t id = ids[i];
        if (id >= nrows)
        {
            set_err(errptr, "id out of range");
            return -1;
        }
        if (db->meta.is_deleted(id))
        {
            set_err(errptr, "id deleted");
            return -1;
        }
        float* dst = out + i * static_cast<size_t>(db->dim);
        db->vectors.row_to_float32(id, dst);
    }
    return 0;
}

int logosdb_result_count(const logosdb_search_result_t* r)
{
    return r ? (int)r->hits.size() : 0;
}

uint64_t logosdb_result_id(const logosdb_search_result_t* r, int i)
{
    return (r && i >= 0 && i < (int)r->hits.size()) ? r->hits[i].id : UINT64_MAX;
}

float logosdb_result_score(const logosdb_search_result_t* r, int i)
{
    return (r && i >= 0 && i < (int)r->hits.size()) ? r->hits[i].score : 0.0f;
}

const char* logosdb_result_text(const logosdb_search_result_t* r, int i)
{
    if (!r || i < 0 || i >= (int)r->hits.size())
        return nullptr;
    return r->hits[i].text.empty() ? nullptr : r->hits[i].text.c_str();
}

const char* logosdb_result_timestamp(const logosdb_search_result_t* r, int i)
{
    if (!r || i < 0 || i >= (int)r->hits.size())
        return nullptr;
    return r->hits[i].timestamp.empty() ? nullptr : r->hits[i].timestamp.c_str();
}

void logosdb_result_free(logosdb_search_result_t* r)
{
    delete r;
}

/* ── Info ──────────────────────────────────────────────────────────── */

size_t logosdb_count(logosdb_t* db)
{
    return db ? db->vectors.n_rows() : 0;
}

size_t logosdb_count_live(logosdb_t* db)
{
    if (!db)
        return 0;
    size_t total = db->vectors.n_rows();
    size_t deleted = db->meta.deleted_count();
    return total >= deleted ? total - deleted : 0;
}

int logosdb_live_ids(logosdb_t* db, uint64_t* out_ids, size_t cap, size_t* n_out)
{
    if (!db || !n_out)
        return -1;

    std::lock_guard<std::mutex> lock(db->mu);

    size_t total = db->vectors.n_rows();
    size_t live = 0;
    for (size_t id = 0; id < total; ++id)
    {
        if (!db->meta.is_deleted(id))
            ++live;
    }

    *n_out = live;
    if (!out_ids || cap == 0)
        return 0;
    if (cap < live)
        return -1;

    size_t w = 0;
    for (size_t id = 0; id < total; ++id)
    {
        if (db->meta.is_deleted(id))
            continue;
        out_ids[w++] = static_cast<uint64_t>(id);
    }
    return 0;
}

int logosdb_dim(logosdb_t* db)
{
    return db ? db->dim : 0;
}

int logosdb_raw_vectors_decode(logosdb_t* db, float* out, size_t out_cap, size_t* n_rows, int* dim)
{
    if (!db || !n_rows || !dim)
        return -1;

    std::lock_guard<std::mutex> lock(db->mu);

    size_t nr = db->vectors.n_rows();
    int d = db->dim;
    if (d <= 0)
    {
        *n_rows = 0;
        *dim = 0;
        return 0;
    }

    size_t need = nr * static_cast<size_t>(d);
    *n_rows = nr;
    *dim = d;

    if (!out || out_cap == 0)
        return 0;
    if (out_cap < need)
        return -1;

    if (db->vectors.dtype() == DTYPE_FLOAT32)
    {
        const float* raw = static_cast<const float*>(db->vectors.data_raw());
        std::memcpy(out, raw, need * sizeof(float));
        return 0;
    }

    std::vector<float> row(static_cast<size_t>(d));
    for (size_t id = 0; id < nr; ++id)
    {
        db->vectors.row_to_float32(id, row.data());
        std::memcpy(
            out + id * static_cast<size_t>(d), row.data(), static_cast<size_t>(d) * sizeof(float));
    }
    return 0;
}

static bool
peek_vectors_dim_dtype(const std::string& vec_path, int& dim, int& dtype_out, std::string& err)
{
    FILE* f = fopen(vec_path.c_str(), "rb");
    if (!f)
    {
        err = "cannot open vectors.bin";
        return false;
    }
    StorageHeader hdr{};
    size_t n = fread(&hdr, 1, sizeof(hdr), f);
    fclose(f);
    if (n != sizeof(hdr))
    {
        err = "vectors.bin too small";
        return false;
    }
    if (hdr.magic != 0x4C4F474FU)
    {
        err = "vectors.bin bad magic";
        return false;
    }
    if (hdr.version != 0 && hdr.version != 1 && hdr.version != 2)
    {
        err = "unsupported vectors.bin version";
        return false;
    }
    uint32_t dtype_u = hdr.dtype;
    if (hdr.version == 0 || hdr.version == 1)
        dtype_u = (uint32_t)DTYPE_FLOAT32;
    if (dtype_u > (uint32_t)DTYPE_INT8)
    {
        err = "invalid dtype";
        return false;
    }
    dim = (int)hdr.dim;
    dtype_out = (int)dtype_u;
    if (dim <= 0)
    {
        err = "invalid dim";
        return false;
    }
    return true;
}

static bool peek_index_distance_metric(const std::string& meta_path, int& distance, bool& have_meta)
{
    have_meta = false;
    distance = LOGOSDB_DIST_IP;
    std::error_code ec;
    if (!std::filesystem::exists(meta_path, ec))
        return true;
    FILE* f = fopen(meta_path.c_str(), "rb");
    if (!f)
        return true;
    char magic[8];
    uint32_t version = 0;
    int32_t dist = 0;
    int32_t d = 0;
    uint8_t pad[12];
    bool ok = fread(magic, 1, sizeof(magic), f) == sizeof(magic) &&
              fread(&version, sizeof(version), 1, f) == 1u &&
              fread(&dist, sizeof(dist), 1, f) == 1u && fread(&d, sizeof(d), 1, f) == 1u &&
              fread(pad, 1, sizeof(pad), f) == sizeof(pad);
    fclose(f);
    if (!ok)
        return true;
    if (std::memcmp(magic, "LOGOSDB\0", 8) != 0 || version != 1u)
        return true;
    if (dist < 0 || dist > 2)
        return true;
    (void)d;
    have_meta = true;
    distance = dist;
    return true;
}

int logosdb_stats_ex(const logosdb_t* db, logosdb_stats_t* out, size_t out_bytes)
{
    if (!db || !out || out_bytes == 0)
        return -1;
    std::memset(out, 0, out_bytes < sizeof(*out) ? out_bytes : sizeof(*out));

    const uint64_t rows_total = db->vectors.n_rows();
    const uint64_t tombstones = db->meta.deleted_count();
    const uint64_t rows_live = rows_total >= tombstones ? rows_total - tombstones : 0;

    out->rows_total = rows_total;
    out->tombstones = tombstones;
    out->rows_live = rows_live;
    out->index_elements = db->index.count();
    out->wal_pending = db->wal.pending_count();
    out->distance_metric = db->distance;
    out->storage_dtype = db->dtype;
    out->put_success = db->st_put_ok.load(std::memory_order_relaxed);
    out->put_failed = db->st_put_fail.load(std::memory_order_relaxed);
    out->put_batch_success = db->st_put_batch_ok.load(std::memory_order_relaxed);
    out->put_batch_failed = db->st_put_batch_fail.load(std::memory_order_relaxed);
    out->search_success = db->st_search_ok.load(std::memory_order_relaxed);
    out->search_failed = db->st_search_fail.load(std::memory_order_relaxed);
    out->search_ts_success = db->st_search_ts_ok.load(std::memory_order_relaxed);
    out->search_ts_failed = db->st_search_ts_fail.load(std::memory_order_relaxed);
    out->delete_success = db->st_delete_ok.load(std::memory_order_relaxed);
    out->delete_failed = db->st_delete_fail.load(std::memory_order_relaxed);
    out->update_success = db->st_update_ok.load(std::memory_order_relaxed);
    out->update_failed = db->st_update_fail.load(std::memory_order_relaxed);
    out->sync_calls = db->st_sync.load(std::memory_order_relaxed);

    if (out_bytes <= LOGOSDB_STATS_V1_BYTES)
        return 0;

    const double tombstone_ratio =
        rows_total > 0 ? static_cast<double>(tombstones) / static_cast<double>(rows_total) : 0.0;

    if (out_bytes >= offsetof(logosdb_stats_t, index_capacity) + sizeof(out->index_capacity))
        out->index_capacity = db->index.max_elements();
    if (out_bytes >= offsetof(logosdb_stats_t, max_capacity) + sizeof(out->max_capacity))
        out->max_capacity = db->max_capacity;
    if (out_bytes >= offsetof(logosdb_stats_t, grow_events) + sizeof(out->grow_events))
        out->grow_events = db->index.grow_events();
    if (out_bytes >= offsetof(logosdb_stats_t, last_grow_ms) + sizeof(out->last_grow_ms))
        out->last_grow_ms = db->index.last_grow_ms();
    if (out_bytes >= offsetof(logosdb_stats_t, tombstone_ratio) + sizeof(out->tombstone_ratio))
        out->tombstone_ratio = tombstone_ratio;
    if (out_bytes >= offsetof(logosdb_stats_t, compact_hint) + sizeof(out->compact_hint))
        out->compact_hint = tombstone_ratio > 0.3 ? 1 : 0;
    if (out_bytes >= offsetof(logosdb_stats_t, ef_search) + sizeof(out->ef_search))
        out->ef_search = db->ef_search;

    return 0;
}

void logosdb_stats(const logosdb_t* db, logosdb_stats_t* out)
{
    if (!db || !out)
        return;
    (void)logosdb_stats_ex(db, out, sizeof(logosdb_stats_t));
}

int logosdb_compact(const char* src_path, const char* dst_path, char** errptr)
{
    if (!src_path || !dst_path)
    {
        set_err(errptr, "null path");
        return -1;
    }
    std::string sp = src_path;
    std::string dp = dst_path;
    int dim = 0;
    int dtype = LOGOSDB_DTYPE_FLOAT32;
    std::string epeek;
    if (!peek_vectors_dim_dtype(sp + "/vectors.bin", dim, dtype, epeek))
    {
        set_err(errptr, epeek);
        return -1;
    }
    int distance = LOGOSDB_DIST_IP;
    bool have_meta = false;
    peek_index_distance_metric(sp + "/hnsw.idx.meta", distance, have_meta);
    (void)have_meta;

    std::error_code ec;
    if (std::filesystem::exists(dp, ec))
    {
        if (!std::filesystem::is_empty(dp, ec))
        {
            set_err(errptr, "destination path is not empty");
            return -1;
        }
    }
    else
    {
        std::filesystem::create_directories(dp, ec);
    }

    logosdb_options_t* o = logosdb_options_create();
    logosdb_options_set_dim(o, dim);
    logosdb_options_set_distance(o, distance);
    logosdb_options_set_dtype(o, dtype);
    char* e2 = nullptr;
    logosdb_t* src = logosdb_open(sp.c_str(), o, &e2);
    if (!src)
    {
        set_err(errptr, e2 ? e2 : "open src failed");
        free(e2);
        logosdb_options_destroy(o);
        return -1;
    }
    free(e2);
    e2 = nullptr;
    logosdb_t* dst = logosdb_open(dp.c_str(), o, &e2);
    logosdb_options_destroy(o);
    if (!dst)
    {
        set_err(errptr, e2 ? e2 : "open dst failed");
        free(e2);
        logosdb_close(src);
        return -1;
    }
    free(e2);

    const size_t n = logosdb_count(src);
    std::vector<float> buf((size_t)dim);
    for (uint64_t id = 0; id < n; ++id)
    {
        std::string text;
        std::string ts;
        {
            std::lock_guard<std::mutex> lk(src->mu);
            if (src->meta.is_deleted(id))
                continue;
            src->vectors.row_to_float32(id, buf.data());
            const MetaRow* mr = src->meta.row(id);
            if (mr)
            {
                text = mr->text;
                ts = mr->timestamp;
            }
        }
        uint64_t nid = logosdb_put(dst,
                                   buf.data(),
                                   dim,
                                   text.empty() ? nullptr : text.c_str(),
                                   ts.empty() ? nullptr : ts.c_str(),
                                   &e2);
        if (nid == UINT64_MAX)
        {
            set_err(errptr, e2 ? e2 : "put during compact failed");
            free(e2);
            logosdb_close(dst);
            logosdb_close(src);
            return -1;
        }
        free(e2);
        e2 = nullptr;
    }

    if (logosdb_sync(dst, &e2) != 0)
    {
        set_err(errptr, e2 ? e2 : "sync dst failed");
        free(e2);
        logosdb_close(dst);
        logosdb_close(src);
        return -1;
    }
    free(e2);

    if (src->producer.present)
    {
        std::string perr;
        if (!write_producer_json_atomic(dp, src->producer, perr))
        {
            set_err(errptr, perr);
            logosdb_close(dst);
            logosdb_close(src);
            return -1;
        }
    }

    logosdb_close(dst);
    logosdb_close(src);
    return 0;
}

const float* logosdb_raw_vectors(logosdb_t* db, size_t* n_rows, int* dim)
{
    if (!db)
    {
        if (n_rows)
            *n_rows = 0;
        if (dim)
            *dim = 0;
        return nullptr;
    }
    if (n_rows)
        *n_rows = db->vectors.n_rows();
    if (dim)
        *dim = db->dim;

    // For reduced precision storage, we cannot return a direct pointer to float32 data
    // because the storage is in a different format. Users should use the C++ API or
    // individual row access for quantized storage.
    StorageDtype dtype = db->vectors.dtype();
    if (dtype != DTYPE_FLOAT32)
    {
        // Return nullptr to indicate this API doesn't work with quantized storage
        if (n_rows)
            *n_rows = 0;
        if (dim)
            *dim = 0;
        return nullptr;
    }
    return static_cast<const float*>(db->vectors.data_raw());
}

/* ── Streaming import/export (#87) ─────────────────────────────────── */

namespace
{
constexpr const char BASE64_ALPHABET[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string base64_encode_floats(const float* data, int dim)
{
    const unsigned char* bytes = reinterpret_cast<const unsigned char*>(data);
    size_t len = static_cast<size_t>(dim) * sizeof(float);
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3)
    {
        unsigned char b[3] = {0, 0, 0};
        size_t n = 0;
        for (size_t j = 0; j < 3 && i + j < len; ++j)
        {
            b[j] = bytes[i + j];
            ++n;
        }
        out += BASE64_ALPHABET[b[0] >> 2];
        out += BASE64_ALPHABET[((b[0] & 0x03) << 4) | (b[1] >> 4)];
        out += (n > 1) ? BASE64_ALPHABET[((b[1] & 0x0F) << 2) | (b[2] >> 6)] : '=';
        out += (n > 2) ? BASE64_ALPHABET[b[2] & 0x3F] : '=';
    }
    return out;
}

int base64_char_value(char c)
{
    if (c >= 'A' && c <= 'Z')
        return c - 'A';
    if (c >= 'a' && c <= 'z')
        return c - 'a' + 26;
    if (c >= '0' && c <= '9')
        return c - '0' + 52;
    if (c == '+')
        return 62;
    if (c == '/')
        return 63;
    if (c == '=')
        return -2;
    return -1;
}

bool base64_decode_floats(const std::string& s, int dim, std::vector<float>& out, std::string& err)
{
    const size_t expected_bytes = static_cast<size_t>(dim) * sizeof(float);
    std::vector<unsigned char> bytes;
    bytes.reserve(expected_bytes);

    size_t len = s.size();
    for (size_t i = 0; i + 3 < len; i += 4)
    {
        int v[4];
        for (int j = 0; j < 4; ++j)
            v[j] = base64_char_value(s[i + j]);
        if (v[0] < 0 || v[0] == -2 || v[1] < 0 || v[1] == -2)
        {
            err = "base64: invalid leading characters";
            return false;
        }
        bytes.push_back(static_cast<unsigned char>((v[0] << 2) | (v[1] >> 4)));
        if (v[2] >= 0)
            bytes.push_back(static_cast<unsigned char>(((v[1] & 0x0F) << 4) | (v[2] >> 2)));
        if (v[3] >= 0)
            bytes.push_back(static_cast<unsigned char>(((v[2] & 0x03) << 6) | v[3]));
    }
    if (bytes.size() < expected_bytes)
    {
        err = "base64: decoded " + std::to_string(bytes.size()) + " bytes, expected " +
              std::to_string(expected_bytes);
        return false;
    }
    out.resize(static_cast<size_t>(dim));
    std::memcpy(out.data(), bytes.data(), expected_bytes);
    return true;
}
}  // namespace

int logosdb_export_ndjson(logosdb_t* db,
                          const char* out_path,
                          uint64_t start_id,
                          uint64_t end_id_exclusive,
                          char** errptr)
{
    if (!db || !out_path)
    {
        set_err(errptr, "export_ndjson: null db or out_path");
        return -1;
    }
    std::lock_guard<std::mutex> lock(db->mu);

    size_t total = db->vectors.n_rows();
    if (end_id_exclusive == 0 || end_id_exclusive > total)
        end_id_exclusive = total;
    if (start_id > end_id_exclusive)
    {
        set_err(errptr, "export_ndjson: start_id > end_id_exclusive");
        return -1;
    }
    int dim = db->dim;
    if (dim <= 0)
    {
        set_err(errptr, "export_ndjson: invalid dim");
        return -1;
    }

    std::ofstream f(out_path, std::ios::binary | std::ios::trunc);
    if (!f)
    {
        set_err(errptr, std::string("export_ndjson: cannot open ") + out_path);
        return -1;
    }

    std::vector<float> row(static_cast<size_t>(dim));
    for (uint64_t id = start_id; id < end_id_exclusive; ++id)
    {
        if (db->meta.is_deleted(id))
            continue;
        db->vectors.row_to_float32(id, row.data());

        auto* m = db->meta.row(id);
        nlohmann::json j;
        j["id"] = id;
        j["vector"] = base64_encode_floats(row.data(), dim);
        j["text"] = (m && !m->text.empty()) ? m->text : "";
        j["timestamp"] = (m && !m->timestamp.empty()) ? m->timestamp : "";
        f << j.dump() << '\n';
        if (!f)
        {
            set_err(errptr, "export_ndjson: write failed");
            return -1;
        }
    }
    f.flush();
    if (!f)
    {
        set_err(errptr, "export_ndjson: flush failed");
        return -1;
    }
    return 0;
}

int logosdb_import_ndjson(logosdb_t* db,
                          const char* in_path,
                          int chunk_size,
                          const char* checkpoint_path,
                          int resume,
                          char** errptr)
{
    if (!db || !in_path)
    {
        set_err(errptr, "import_ndjson: null db or in_path");
        return -1;
    }
    if (chunk_size <= 0)
        chunk_size = 1024;

    std::ifstream f(in_path, std::ios::binary);
    if (!f)
    {
        set_err(errptr, std::string("import_ndjson: cannot open ") + in_path);
        return -1;
    }

    uint64_t start_byte = 0;
    uint64_t rows_imported = 0;
    if (resume && checkpoint_path)
    {
        std::ifstream cp(checkpoint_path);
        if (cp)
        {
            try
            {
                nlohmann::json j;
                cp >> j;
                if (j.contains("byte_offset"))
                    start_byte = j["byte_offset"].get<uint64_t>();
                if (j.contains("rows_imported"))
                    rows_imported = j["rows_imported"].get<uint64_t>();
            }
            catch (const std::exception& e)
            {
                set_err(errptr, std::string("import_ndjson: bad checkpoint json: ") + e.what());
                return -1;
            }
        }
    }
    if (start_byte > 0)
    {
        f.seekg(static_cast<std::streamoff>(start_byte), std::ios::beg);
        if (!f)
        {
            set_err(errptr, "import_ndjson: cannot seek to checkpoint offset");
            return -1;
        }
    }

    int dim = db->dim;
    std::vector<float> chunk_vecs;
    std::vector<std::string> chunk_texts;
    std::vector<std::string> chunk_ts;
    chunk_vecs.reserve(static_cast<size_t>(chunk_size) * static_cast<size_t>(dim));
    chunk_texts.reserve(static_cast<size_t>(chunk_size));
    chunk_ts.reserve(static_cast<size_t>(chunk_size));
    std::vector<uint64_t> out_ids(static_cast<size_t>(chunk_size));

    auto flush_chunk = [&](int n) -> int
    {
        if (n <= 0)
            return 0;
        std::vector<const char*> text_ptrs(static_cast<size_t>(n));
        std::vector<const char*> ts_ptrs(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i)
        {
            text_ptrs[i] = chunk_texts[i].empty() ? nullptr : chunk_texts[i].c_str();
            ts_ptrs[i] = chunk_ts[i].empty() ? nullptr : chunk_ts[i].c_str();
        }
        char* berr = nullptr;
        int rc = logosdb_put_batch(
            db, chunk_vecs.data(), n, dim, text_ptrs.data(), ts_ptrs.data(), out_ids.data(), &berr);
        if (rc != 0)
        {
            set_err(errptr, berr ? berr : "import_ndjson: put_batch failed");
            free(berr);
            return -1;
        }
        free(berr);
        chunk_vecs.clear();
        chunk_texts.clear();
        chunk_ts.clear();
        return 0;
    };

    auto write_checkpoint = [&](uint64_t byte_off) -> int
    {
        if (!checkpoint_path)
            return 0;
        nlohmann::json cp;
        cp["version"] = 1;
        cp["byte_offset"] = byte_off;
        cp["rows_imported"] = rows_imported;
        std::string tmp = std::string(checkpoint_path) + ".tmp";
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out)
            {
                set_err(errptr, "import_ndjson: cannot write checkpoint tmp");
                return -1;
            }
            out << cp.dump() << '\n';
        }
        std::error_code ec;
        std::filesystem::rename(tmp, checkpoint_path, ec);
        if (ec)
        {
            set_err(errptr, std::string("import_ndjson: rename checkpoint: ") + ec.message());
            return -1;
        }
        return 0;
    };

    std::string line;
    int n_in_chunk = 0;
    while (std::getline(f, line))
    {
        if (line.empty())
            continue;
        // Strip an optional trailing CR (Windows line endings).
        if (line.back() == '\r')
            line.pop_back();
        if (line.empty())
            continue;

        NdjsonLine parsed = parse_ndjson_line(line, dim);
        if (!parsed.ok)
        {
            set_err(errptr, std::string("import_ndjson: ") + parsed.error);
            return -1;
        }
        chunk_vecs.insert(chunk_vecs.end(), parsed.vector.begin(), parsed.vector.end());
        chunk_texts.push_back(std::move(parsed.text));
        chunk_ts.push_back(std::move(parsed.timestamp));
        ++n_in_chunk;

        if (n_in_chunk >= chunk_size)
        {
            if (flush_chunk(n_in_chunk) != 0)
                return -1;
            rows_imported += static_cast<uint64_t>(n_in_chunk);
            n_in_chunk = 0;
            auto pos = f.tellg();
            uint64_t byte_off = pos >= 0 ? static_cast<uint64_t>(pos) : 0u;
            if (write_checkpoint(byte_off) != 0)
                return -1;
        }
    }
    if (n_in_chunk > 0)
    {
        if (flush_chunk(n_in_chunk) != 0)
            return -1;
        rows_imported += static_cast<uint64_t>(n_in_chunk);
    }
    if (checkpoint_path)
    {
        // EOF: write the input file size so a subsequent --resume becomes a no-op.
        std::error_code ec;
        uint64_t byte_off = static_cast<uint64_t>(std::filesystem::file_size(in_path, ec));
        if (ec)
            byte_off = 0;
        if (write_checkpoint(byte_off) != 0)
            return -1;
    }
    return 0;
}

/* ── Vector utilities ──────────────────────────────────────────────── */

#include <cmath>

int logosdb_l2_normalize(float* vec, int dim)
{
    if (!vec || dim <= 0)
        return -1;

    double sq_sum = 0.0;
    for (int i = 0; i < dim; ++i)
    {
        sq_sum += (double)vec[i] * (double)vec[i];
    }

    double norm = std::sqrt(sq_sum);
    if (norm == 0.0)
        return -1;  // Zero norm - cannot normalize

    float scale = (float)(1.0 / norm);
    for (int i = 0; i < dim; ++i)
    {
        vec[i] *= scale;
    }
    return 0;
}

/* C++ convenience wrappers */
namespace logosdb
{

void DB::set_ef_search(int ef)
{
    char* err = nullptr;
    if (logosdb_set_ef_search(db_, ef, &err) != 0)
    {
        std::string msg = err ? err : "unknown";
        free(err);
        throw std::runtime_error("logosdb_set_ef_search: " + msg);
    }
}

std::vector<SearchHit>
DB::search_filtered(const std::vector<float>& query, int top_k, const logosdb_id_filter_t& f)
{
    char* err = nullptr;
    logosdb_search_result_t* r =
        logosdb_search_filtered(db_, query.data(), (int)query.size(), top_k, &f, &err);
    if (err)
    {
        std::string msg(err);
        free(err);
        throw std::runtime_error("logosdb_search_filtered: " + msg);
    }
    std::vector<SearchHit> hits;
    int n = logosdb_result_count(r);
    hits.reserve(n);
    for (int i = 0; i < n; ++i)
    {
        SearchHit h;
        h.id = logosdb_result_id(r, i);
        h.score = logosdb_result_score(r, i);
        const char* t = logosdb_result_text(r, i);
        if (t)
            h.text = t;
        const char* ts = logosdb_result_timestamp(r, i);
        if (ts)
            h.timestamp = ts;
        hits.push_back(std::move(h));
    }
    logosdb_result_free(r);
    return hits;
}

DB::SearchBatchResult
DB::search_batch(const std::vector<float>& queries_flat, int n, int k, const logosdb_id_filter_t& f)
{
    if ((int)queries_flat.size() != n * dim())
        throw std::runtime_error("search_batch: queries_flat size mismatch");
    SearchBatchResult out;
    out.ids.resize(static_cast<size_t>(n) * static_cast<size_t>(k));
    out.scores.resize(static_cast<size_t>(n) * static_cast<size_t>(k));
    char* err = nullptr;
    if (logosdb_search_batch(
            db_, queries_flat.data(), n, dim(), k, &f, out.ids.data(), out.scores.data(), &err) !=
        0)
    {
        std::string msg = err ? err : "unknown";
        free(err);
        throw std::runtime_error("logosdb_search_batch: " + msg);
    }
    return out;
}

std::vector<float> DB::get_many(const std::vector<uint64_t>& ids)
{
    if (ids.empty())
        return {};
    std::vector<float> out(ids.size() * static_cast<size_t>(dim()));
    char* err = nullptr;
    if (logosdb_get_many(db_, ids.data(), ids.size(), out.data(), out.size(), &err) != 0)
    {
        std::string msg = err ? err : "unknown";
        free(err);
        throw std::runtime_error("logosdb_get_many: " + msg);
    }
    return out;
}

bool l2_normalize(std::vector<float>& v)
{
    if (v.empty())
        return false;
    return logosdb_l2_normalize(v.data(), (int)v.size()) == 0;
}

std::vector<float> l2_normalized(std::vector<float> v)
{
    l2_normalize(v);
    return v;  // NRVO should elide the copy
}

}  // namespace logosdb
