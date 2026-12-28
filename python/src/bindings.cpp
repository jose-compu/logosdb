#include <logosdb/logosdb.h>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace py = pybind11;

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

static void apply_producer_option(logosdb::Options& o, const py::object& producer_obj)
{
    if (producer_obj.is_none())
        return;
    const py::dict d = producer_obj.cast<py::dict>();
    logosdb::Producer p;
    p.model_id = py::cast<std::string>(d["model_id"]);
    p.point = py::cast<std::string>(d["point"]);
    p.dim = d.contains("dim") ? py::cast<int>(d["dim"]) : o.dim;
    p.dtype = d.contains("dtype") ? py::cast<int>(d["dtype"]) : o.dtype;
    o.has_producer = true;
    o.producer = std::move(p);
}

static logosdb::Producer producer_from_dict(const py::dict& d, int default_dim, int default_dtype)
{
    logosdb::Producer p;
    p.model_id = py::cast<std::string>(d["model_id"]);
    p.point = py::cast<std::string>(d["point"]);
    p.dim = d.contains("dim") ? py::cast<int>(d["dim"]) : default_dim;
    p.dtype = d.contains("dtype") ? py::cast<int>(d["dtype"]) : default_dtype;
    return p;
}

static void maybe_check_producer(logosdb::DB& self, const py::object& producer_obj)
{
    if (producer_obj.is_none())
        return;
    const int storage_dtype = static_cast<int>(self.get_stats().storage_dtype);
    self.check_producer(
        producer_from_dict(producer_obj.cast<py::dict>(), self.dim(), storage_dtype));
}

static std::vector<float> to_vector(const FloatArray& arr, const char* name)
{
    auto buf = arr.request();
    if (buf.ndim != 1)
    {
        throw py::value_error(std::string(name) + " must be a 1-D float32 array");
    }
    const float* data = static_cast<const float*>(buf.ptr);
    return std::vector<float>(data, data + buf.shape[0]);
}

PYBIND11_MODULE(_core, m)
{
    m.doc() = "LogosDB — fast semantic vector database (HNSW + mmap)";

#ifdef LOGOSDB_PY_VERSION
    m.attr("__version__") = LOGOSDB_PY_VERSION;
#else
    m.attr("__version__") = LOGOSDB_VERSION_STRING;
#endif
    m.attr("LOGOSDB_VERSION") = LOGOSDB_VERSION_STRING;

    // Distance metric constants
    m.attr("DIST_IP") = LOGOSDB_DIST_IP;
    m.attr("DIST_COSINE") = LOGOSDB_DIST_COSINE;
    m.attr("DIST_L2") = LOGOSDB_DIST_L2;
    m.attr("DTYPE_FLOAT32") = LOGOSDB_DTYPE_FLOAT32;
    m.attr("DTYPE_FLOAT16") = LOGOSDB_DTYPE_FLOAT16;
    m.attr("DTYPE_INT8") = LOGOSDB_DTYPE_INT8;

    m.def(
        "compact",
        [](const std::string& src, const std::string& dst) { logosdb::compact(src, dst); },
        py::arg("src"),
        py::arg("dst"),
        "Copy live rows from src database directory into dst (drops tombstones; dst must be "
        "empty).");

    // ── SearchHit ──────────────────────────────────────────────────
    py::class_<logosdb::SearchHit>(
        m, "SearchHit", "A single search result: id, score, and optional text/timestamp metadata.")
        .def_readonly("id", &logosdb::SearchHit::id)
        .def_readonly("score", &logosdb::SearchHit::score)
        .def_readonly("text", &logosdb::SearchHit::text)
        .def_readonly("timestamp", &logosdb::SearchHit::timestamp)
        .def("__repr__",
             [](const logosdb::SearchHit& h)
             {
                 return "SearchHit(id=" + std::to_string(h.id) +
                        ", score=" + std::to_string(h.score) + ", text=" + h.text +
                        ", timestamp=" + h.timestamp + ")";
             })
        .def("__iter__",
             [](const logosdb::SearchHit& h)
             { return py::iter(py::make_tuple(h.id, h.score, h.text, h.timestamp)); });

    // ── Row (get-by-id) ────────────────────────────────────────────
    py::class_<logosdb::Row>(
        m, "Row", "A fetched live row: id, embedding (float32), and optional text/timestamp.")
        .def_readonly("id", &logosdb::Row::id)
        .def_readonly("text", &logosdb::Row::text)
        .def_readonly("timestamp", &logosdb::Row::timestamp)
        .def_property_readonly("embedding",
                               [](const logosdb::Row& row)
                               {
                                   py::array_t<float> arr(
                                       static_cast<py::ssize_t>(row.embedding.size()));
                                   if (!row.embedding.empty())
                                   {
                                       std::memcpy(arr.mutable_data(),
                                                   row.embedding.data(),
                                                   row.embedding.size() * sizeof(float));
                                   }
                                   return arr;
                               })
        .def("__repr__",
             [](const logosdb::Row& row)
             {
                 return "Row(id=" + std::to_string(row.id) +
                        ", dim=" + std::to_string(row.embedding.size()) + ", text=" + row.text +
                        ", timestamp=" + row.timestamp + ")";
             });

    // ── DB ─────────────────────────────────────────────────────────
    py::class_<logosdb::DB>(m, "DB", "A LogosDB database handle. One process per database path.")
        .def(py::init(
                 [](const std::string& path,
                    int dim,
                    size_t max_elements,
                    size_t max_capacity,
                    int ef_construction,
                    int M,
                    int ef_search,
                    int distance,
                    int dtype,
                    size_t max_text,
                    bool exclusive,
                    size_t random_seed,
                    py::object producer)
                 {
                     logosdb::Options o;
                     o.dim = dim;
                     o.max_elements = max_elements;
                     o.max_capacity = max_capacity;
                     o.ef_construction = ef_construction;
                     o.M = M;
                     o.ef_search = ef_search;
                     o.distance = distance;
                     o.dtype = dtype;
                     o.max_text = max_text;
                     o.exclusive = exclusive ? 1 : 0;
                     o.random_seed = random_seed;
                     apply_producer_option(o, producer);
                     return std::make_unique<logosdb::DB>(path, o);
                 }),
             py::arg("path"),
             py::arg("dim"),
             py::arg("max_elements") = 1000000,
             py::arg("max_capacity") = 0,
             py::arg("ef_construction") = 200,
             py::arg("M") = 16,
             py::arg("ef_search") = 1600,
             py::arg("distance") = LOGOSDB_DIST_IP,
             py::arg("dtype") = LOGOSDB_DTYPE_FLOAT32,
             py::arg("max_text") = 0,
             py::arg("exclusive") = false,
             py::arg("random_seed") = 100,
             py::kw_only(),
             py::arg("producer") = py::none(),
             R"doc(Open or create a database at `path`.

Args:
    path: directory to store vectors/metadata/index files.
    dim: vector dimensionality. Fixed at creation; enforced on reopen.
    max_elements: initial HNSW capacity (default 1,000,000); doubles when full.
    max_capacity: optional hard slot cap (0 = unlimited; not persisted on disk).
    ef_construction: HNSW build-time search width (default 200).
    M: HNSW graph out-degree (default 16).
    ef_search: HNSW query-time search width (default 1600, range 1..4096). Out of range, construction raises.
    distance: distance metric (DIST_IP, DIST_COSINE, or DIST_L2; default DIST_IP).
    dtype: on-disk storage (DTYPE_FLOAT32, DTYPE_FLOAT16, or DTYPE_INT8; default DTYPE_FLOAT32).
           Must match when reopening an existing database.
    max_text: max stored text bytes per row (0 = unlimited).
    exclusive: when True, block a second process from opening this directory.
    random_seed: HNSW construction RNG seed (default 100). Affects new index topology only.
)doc")

        .def(
            "put",
            [](logosdb::DB& self,
               FloatArray embedding,
               const std::string& text,
               const std::string& timestamp,
               py::object producer)
            {
                maybe_check_producer(self, producer);
                return self.put(to_vector(embedding, "embedding"), text, timestamp);
            },
            py::arg("embedding"),
            py::arg("text") = "",
            py::arg("timestamp") = "",
            py::kw_only(),
            py::arg("producer") = py::none(),
            "Insert a vector. Returns the new row id.")

        .def(
            "put_batch",
            [](logosdb::DB& self,
               py::array_t<float, py::array::c_style | py::array::forcecast> embeddings,
               py::object texts_obj,
               py::object timestamps_obj,
               py::object producer)
            {
                maybe_check_producer(self, producer);
                auto buf = embeddings.request();
                if (buf.ndim != 2)
                {
                    throw py::value_error("embeddings must be a 2-D float32 array (n, dim)");
                }
                int n = (int)buf.shape[0];
                int dim = (int)buf.shape[1];
                if (dim != self.dim())
                {
                    throw py::value_error("embeddings dim does not match DB.dim");
                }
                std::vector<float> flat(static_cast<size_t>(n) * static_cast<size_t>(dim));
                std::memcpy(flat.data(), buf.ptr, flat.size() * sizeof(float));

                std::vector<std::string> texts;
                if (!texts_obj.is_none())
                {
                    texts = py::cast<std::vector<std::string>>(texts_obj);
                    if ((int)texts.size() != n)
                        throw py::value_error("len(texts) must equal embeddings.shape[0]");
                }
                std::vector<std::string> timestamps;
                if (!timestamps_obj.is_none())
                {
                    timestamps = py::cast<std::vector<std::string>>(timestamps_obj);
                    if ((int)timestamps.size() != n)
                        throw py::value_error("len(timestamps) must equal embeddings.shape[0]");
                }
                std::vector<uint64_t> ids;
                {
                    py::gil_scoped_release release;
                    ids = self.put_batch(flat, n, texts, timestamps);
                }
                return ids;
            },
            py::arg("embeddings"),
            py::arg("texts") = py::none(),
            py::arg("timestamps") = py::none(),
            py::kw_only(),
            py::arg("producer") = py::none(),
            R"doc(Insert n vectors in one chunked, WAL-aware call.

Args:
    embeddings: 2-D float32 array of shape (n, dim).
    texts: optional list[str] of length n (per-row metadata; "" allowed).
    timestamps: optional list[str] of length n (ISO 8601 or empty).

Returns:
    list[int]: the n new row ids (contiguous).

Durability matches per-row `put`: rows are WAL-protected before being
written to the vector/metadata stores; the WAL is fsynced once per chunk
(default chunk size 1024; override with `LOGOSDB_BATCH_CHUNK_SIZE`).
)doc")

        .def(
            "export_ndjson",
            [](logosdb::DB& self,
               const std::string& out_path,
               uint64_t start_id,
               uint64_t end_id_exclusive)
            {
                py::gil_scoped_release release;
                self.export_ndjson(out_path, start_id, end_id_exclusive);
            },
            py::arg("out_path"),
            py::arg("start_id") = 0,
            py::arg("end_id_exclusive") = 0,
            "Stream live rows in [start_id, end_id_exclusive) to `out_path` as NDJSON. "
            "Bounded memory (O(dim) per row). Pass end_id_exclusive=0 for 'until count()'.")

        .def(
            "import_ndjson",
            [](logosdb::DB& self,
               const std::string& in_path,
               int chunk_size,
               const std::string& checkpoint_path,
               bool resume)
            {
                py::gil_scoped_release release;
                self.import_ndjson(in_path, chunk_size, checkpoint_path, resume);
            },
            py::arg("in_path"),
            py::arg("chunk_size") = 1024,
            py::arg("checkpoint_path") = "",
            py::arg("resume") = false,
            "Stream NDJSON into the DB with chunked, WAL-aware put_batch. "
            "Optional `checkpoint_path` lets a later call `--resume` past the byte_offset.")

        .def(
            "delete",
            [](logosdb::DB& self, uint64_t id) { self.del(id); },
            py::arg("id"),
            "Tombstone the row with the given id. Excluded from future searches.")

        .def(
            "update",
            [](logosdb::DB& self,
               uint64_t id,
               FloatArray embedding,
               const std::string& text,
               const std::string& timestamp,
               py::object producer)
            {
                maybe_check_producer(self, producer);
                return self.update(id, to_vector(embedding, "embedding"), text, timestamp);
            },
            py::arg("id"),
            py::arg("embedding"),
            py::arg("text") = "",
            py::arg("timestamp") = "",
            py::kw_only(),
            py::arg("producer") = py::none(),
            "Replace the row with the given id. Returns the NEW id (delete + put).")

        .def(
            "replace",
            [](logosdb::DB& self,
               uint64_t id,
               FloatArray embedding,
               py::object text,
               py::object timestamp,
               py::object producer)
            {
                maybe_check_producer(self, producer);
                auto vec = to_vector(embedding, "embedding");
                std::string t_str, ts_str;
                const std::string* t_ptr = nullptr;
                const std::string* ts_ptr = nullptr;
                if (!text.is_none())
                {
                    t_str = text.cast<std::string>();
                    t_ptr = &t_str;
                }
                if (!timestamp.is_none())
                {
                    ts_str = timestamp.cast<std::string>();
                    ts_ptr = &ts_str;
                }
                py::gil_scoped_release release;
                self.replace(id, vec, t_ptr, ts_ptr);
            },
            py::arg("id"),
            py::arg("embedding"),
            py::arg("text") = py::none(),
            py::arg("timestamp") = py::none(),
            py::kw_only(),
            py::arg("producer") = py::none(),
            "Overwrite an existing live row id in place without consuming a new max_elements slot.")

        .def(
            "upsert_by_key",
            [](logosdb::DB& self,
               const std::string& key,
               FloatArray embedding,
               const std::string& text,
               const std::string& timestamp,
               py::object producer)
            {
                maybe_check_producer(self, producer);
                auto vec = to_vector(embedding, "embedding");
                py::gil_scoped_release release;
                return self.upsert_by_key(key, vec, text, timestamp);
            },
            py::arg("key"),
            py::arg("embedding"),
            py::arg("text") = "",
            py::arg("timestamp") = "",
            py::kw_only(),
            py::arg("producer") = py::none(),
            "Experimental: insert or update a row by external string key, reusing the row slot on "
            "update.")

        .def(
            "get_id_by_key",
            [](const logosdb::DB& self, const std::string& key) -> py::object
            {
                uint64_t id = 0;
                bool found = false;
                {
                    py::gil_scoped_release release;
                    found = self.get_id_by_key(key, id);
                }
                if (!found)
                    return py::none();
                return py::int_(id);
            },
            py::arg("key"),
            "Experimental: resolve an external string key to its live row id, or None if not "
            "found.")

        .def("get_by_key",
             &logosdb::DB::get_by_key,
             py::arg("key"),
             "Experimental: fetch a live row by external string key.")

        .def("delete_by_key",
             &logosdb::DB::delete_by_key,
             py::arg("key"),
             "Experimental: delete a live row by external string key.")

        .def(
            "set_payload",
            [](logosdb::DB& self,
               uint64_t id,
               uint32_t label,
               float y,
               uint64_t tag_bits,
               uint8_t flags)
            {
                logosdb_payload_t p{};
                p.label = label;
                p.y = y;
                p.tag_bits = tag_bits;
                p.flags = flags;
                py::gil_scoped_release release;
                self.set_payload(id, p);
            },
            py::arg("id"),
            py::arg("label") = 0,
            py::arg("y") = 0.0f,
            py::arg("tag_bits") = 0,
            py::arg("flags") = 0,
            "Experimental: set fixed payload record (label, y, tag_bits, flags) for a live row id.")

        .def(
            "set_payload_batch",
            [](logosdb::DB& self,
               py::array_t<uint64_t, py::array::c_style | py::array::forcecast> ids,
               py::array_t<uint32_t, py::array::c_style | py::array::forcecast> labels,
               py::array_t<float, py::array::c_style | py::array::forcecast> ys,
               py::array_t<uint64_t, py::array::c_style | py::array::forcecast> tag_bits,
               py::object flags_obj)
            {
                auto r_ids = ids.request();
                auto r_lbl = labels.request();
                auto r_ys = ys.request();
                auto r_tb = tag_bits.request();
                const size_t n = static_cast<size_t>(r_ids.size);
                if (static_cast<size_t>(r_lbl.size) != n || static_cast<size_t>(r_ys.size) != n ||
                    static_cast<size_t>(r_tb.size) != n)
                {
                    throw std::invalid_argument("set_payload_batch: array lengths must match");
                }
                std::vector<uint64_t> id_vec(static_cast<const uint64_t*>(r_ids.ptr),
                                             static_cast<const uint64_t*>(r_ids.ptr) + n);
                std::vector<logosdb_payload_t> p_vec(n);
                const auto* lp = static_cast<const uint32_t*>(r_lbl.ptr);
                const auto* yp = static_cast<const float*>(r_ys.ptr);
                const auto* tp = static_cast<const uint64_t*>(r_tb.ptr);
                std::vector<uint8_t> fl_vec;
                if (!flags_obj.is_none())
                {
                    auto fl = flags_obj.cast<
                        py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>();
                    auto r_fl = fl.request();
                    if (static_cast<size_t>(r_fl.size) != n)
                        throw std::invalid_argument("set_payload_batch: flags length mismatch");
                    fl_vec.assign(static_cast<const uint8_t*>(r_fl.ptr),
                                  static_cast<const uint8_t*>(r_fl.ptr) + n);
                }
                for (size_t i = 0; i < n; ++i)
                {
                    p_vec[i] = logosdb_payload_t{};
                    p_vec[i].label = lp[i];
                    p_vec[i].y = yp[i];
                    p_vec[i].tag_bits = tp[i];
                    p_vec[i].flags = fl_vec.empty() ? 0 : fl_vec[i];
                }
                py::gil_scoped_release release;
                self.set_payload_batch(id_vec, p_vec);
            },
            py::arg("ids"),
            py::arg("labels"),
            py::arg("ys"),
            py::arg("tag_bits"),
            py::arg("flags") = py::none(),
            "Experimental: set fixed payload records for multiple live rows in one durable write.")

        .def(
            "get_payload",
            [](const logosdb::DB& self, uint64_t id) -> py::object
            {
                logosdb_payload_t p{};
                bool found = false;
                {
                    py::gil_scoped_release release;
                    found = self.get_payload(id, p);
                }
                if (!found)
                    return py::none();
                py::dict d;
                d["label"] = p.label;
                d["y"] = p.y;
                d["tag_bits"] = p.tag_bits;
                d["flags"] = p.flags;
                return d;
            },
            py::arg("id"),
            "Experimental: get payload record dict for a live row id, or None if not set.")

        .def(
            "search_payload",
            [](logosdb::DB& self,
               FloatArray query,
               int top_k,
               py::object label,
               uint64_t tag_bits_all,
               uint64_t tag_bits_any,
               uint64_t tag_bits_none,
               py::object ef_search,
               py::object producer)
            {
                maybe_check_producer(self, producer);
                auto qv = to_vector(query, "query");
                logosdb_payload_filter_t f;
                logosdb_payload_filter_init(&f);
                if (!label.is_none())
                {
                    f.has_label = 1;
                    f.label = label.cast<uint32_t>();
                }
                f.tag_bits_all = tag_bits_all;
                f.tag_bits_any = tag_bits_any;
                f.tag_bits_none = tag_bits_none;
                if (!ef_search.is_none())
                    f.ef_search = ef_search.cast<int>();
                py::gil_scoped_release release;
                return self.search_payload(qv, top_k, f);
            },
            py::arg("query"),
            py::arg("top_k") = 5,
            py::kw_only(),
            py::arg("label") = py::none(),
            py::arg("tag_bits_all") = 0,
            py::arg("tag_bits_any") = 0,
            py::arg("tag_bits_none") = 0,
            py::arg("ef_search") = py::none(),
            py::arg("producer") = py::none(),
            "Experimental: HNSW search filtered by integer payload predicates (label, tag_bits).")

        .def("get",
             &logosdb::DB::get,
             py::arg("id"),
             "Fetch a live row by id. Returns Row(id, embedding, text, timestamp). "
             "Raises RuntimeError if the id is out of range or tombstoned.")

        .def("set_ef_search",
             &logosdb::DB::set_ef_search,
             py::arg("ef"),
             "Set the stored HNSW query beam (1..4096).")

        .def(
            "search",
            [](logosdb::DB& self,
               FloatArray query,
               int top_k,
               py::object allow,
               py::object deny,
               py::object min_score,
               const std::string& ts_from,
               const std::string& ts_to,
               bool skip_empty_ts,
               py::object ef_search,
               py::object producer)
            {
                maybe_check_producer(self, producer);
                auto qv = to_vector(query, "query");
                const bool use_filter =
                    !(allow.is_none() && deny.is_none() && min_score.is_none() && ts_from.empty() &&
                      ts_to.empty() && !skip_empty_ts && ef_search.is_none());
                if (!use_filter)
                {
                    py::gil_scoped_release release;
                    return self.search(qv, top_k);
                }
                logosdb_id_filter_t f;
                logosdb_id_filter_init(&f);
                std::vector<uint64_t> allow_copy;
                std::vector<uint64_t> deny_copy;
                if (!allow.is_none())
                {
                    auto arr = allow.cast<py::array_t<uint64_t, py::array::c_style>>();
                    auto r = arr.request();
                    allow_copy.assign(static_cast<const uint64_t*>(r.ptr),
                                      static_cast<const uint64_t*>(r.ptr) + r.size);
                    f.allow = allow_copy.data();
                    f.n_allow = allow_copy.size();
                }
                if (!deny.is_none())
                {
                    auto arr = deny.cast<py::array_t<uint64_t, py::array::c_style>>();
                    auto r = arr.request();
                    deny_copy.assign(static_cast<const uint64_t*>(r.ptr),
                                     static_cast<const uint64_t*>(r.ptr) + r.size);
                    f.deny = deny_copy.data();
                    f.n_deny = deny_copy.size();
                }
                if (!min_score.is_none())
                    f.min_score = min_score.cast<float>();
                if (!ts_from.empty())
                    f.ts_from = ts_from.c_str();
                if (!ts_to.empty())
                    f.ts_to = ts_to.c_str();
                f.skip_empty_ts = skip_empty_ts ? 1 : 0;
                if (!ef_search.is_none())
                    f.ef_search = ef_search.cast<int>();
                py::gil_scoped_release release;
                return self.search_filtered(qv, top_k, f);
            },
            py::arg("query"),
            py::arg("top_k") = 5,
            py::kw_only(),
            py::arg("allow") = py::none(),
            py::arg("deny") = py::none(),
            py::arg("min_score") = py::none(),
            py::arg("ts_from") = "",
            py::arg("ts_to") = "",
            py::arg("skip_empty_ts") = false,
            py::arg("ef_search") = py::none(),
            py::arg("producer") = py::none(),
            "Top-k search, optionally with id/score/timestamp filters.")

        .def(
            "producer",
            [](const logosdb::DB& self) -> py::object
            {
                const auto p = self.producer();
                if (!p)
                    return py::none();
                py::dict d;
                d["model_id"] = p->model_id;
                d["point"] = p->point;
                d["dim"] = p->dim;
                d["dtype"] = p->dtype;
                return std::move(d);
            },
            "Return producer tag dict or None.")

        .def(
            "check_producer",
            [](logosdb::DB& self, const py::dict& producer)
            {
                const int storage_dtype = static_cast<int>(self.get_stats().storage_dtype);
                self.check_producer(producer_from_dict(producer, self.dim(), storage_dtype));
            },
            py::arg("producer"),
            "Raise RuntimeError when the dict does not match the database producer tag.")

        .def(
            "search_batch",
            [](logosdb::DB& self,
               FloatArray queries,
               int k,
               py::object allow,
               py::object deny,
               py::object min_score,
               const std::string& ts_from,
               const std::string& ts_to,
               bool skip_empty_ts,
               py::object ef_search)
            {
                auto buf = queries.request();
                if (buf.ndim != 2)
                    throw py::value_error("queries must be 2-D float32");
                const int n = static_cast<int>(buf.shape[0]);
                const int dim = static_cast<int>(buf.shape[1]);
                if (dim != self.dim())
                    throw py::value_error("query dimension mismatch");
                std::vector<float> flat(static_cast<size_t>(n) * static_cast<size_t>(dim));
                std::memcpy(flat.data(), buf.ptr, flat.size() * sizeof(float));
                logosdb_id_filter_t f;
                logosdb_id_filter_init(&f);
                std::vector<uint64_t> allow_copy;
                std::vector<uint64_t> deny_copy;
                if (!allow.is_none())
                {
                    auto arr = allow.cast<py::array_t<uint64_t, py::array::c_style>>();
                    auto r = arr.request();
                    allow_copy.assign(static_cast<const uint64_t*>(r.ptr),
                                      static_cast<const uint64_t*>(r.ptr) + r.size);
                    f.allow = allow_copy.data();
                    f.n_allow = allow_copy.size();
                }
                if (!deny.is_none())
                {
                    auto arr = deny.cast<py::array_t<uint64_t, py::array::c_style>>();
                    auto r = arr.request();
                    deny_copy.assign(static_cast<const uint64_t*>(r.ptr),
                                     static_cast<const uint64_t*>(r.ptr) + r.size);
                    f.deny = deny_copy.data();
                    f.n_deny = deny_copy.size();
                }
                if (!min_score.is_none())
                    f.min_score = min_score.cast<float>();
                if (!ts_from.empty())
                    f.ts_from = ts_from.c_str();
                if (!ts_to.empty())
                    f.ts_to = ts_to.c_str();
                f.skip_empty_ts = skip_empty_ts ? 1 : 0;
                if (!ef_search.is_none())
                    f.ef_search = ef_search.cast<int>();
                logosdb::DB::SearchBatchResult batch;
                {
                    py::gil_scoped_release release;
                    batch = self.search_batch(flat, n, k, f);
                }
                std::vector<py::ssize_t> shape{n, k};
                py::array_t<uint64_t> ids(shape);
                py::array_t<float> scores(shape);
                std::memcpy(
                    ids.mutable_data(), batch.ids.data(), batch.ids.size() * sizeof(uint64_t));
                std::memcpy(scores.mutable_data(),
                            batch.scores.data(),
                            batch.scores.size() * sizeof(float));
                return py::make_tuple(ids, scores);
            },
            py::arg("queries"),
            py::arg("k") = 10,
            py::kw_only(),
            py::arg("allow") = py::none(),
            py::arg("deny") = py::none(),
            py::arg("min_score") = py::none(),
            py::arg("ts_from") = "",
            py::arg("ts_to") = "",
            py::arg("skip_empty_ts") = false,
            py::arg("ef_search") = py::none(),
            "Batch filtered search; returns (ids, scores) shaped (n, k).")

        .def(
            "get_many",
            [](logosdb::DB& self, py::array_t<uint64_t, py::array::c_style> ids)
            {
                auto r = ids.request();
                std::vector<uint64_t> idv(r.size);
                std::memcpy(idv.data(), r.ptr, idv.size() * sizeof(uint64_t));
                std::vector<float> flat;
                {
                    py::gil_scoped_release release;
                    flat = self.get_many(idv);
                }
                const int dim = self.dim();
                std::vector<py::ssize_t> out_shape{static_cast<py::ssize_t>(idv.size()), dim};
                py::array_t<float> out(out_shape);
                std::memcpy(out.mutable_data(), flat.data(), flat.size() * sizeof(float));
                return out;
            },
            py::arg("ids"),
            "Fetch embeddings for many ids; shape (n, dim) float32.")

        .def(
            "search_ts_range",
            [](logosdb::DB& self,
               FloatArray query,
               int top_k,
               const std::string& ts_from,
               const std::string& ts_to,
               int candidate_k,
               bool skip_empty_ts)
            {
                return self.search_ts_range(
                    to_vector(query, "query"), top_k, ts_from, ts_to, candidate_k, skip_empty_ts);
            },
            py::arg("query"),
            py::arg("top_k") = 5,
            py::arg("ts_from") = "",
            py::arg("ts_to") = "",
            py::arg("candidate_k") = 0,
            py::arg("skip_empty_ts") = false,
            R"doc(Search with timestamp range filter.

Args:
    query: query vector (1-D float32 numpy array).
    top_k: number of results to return.
    ts_from: start timestamp (ISO 8601, inclusive), empty for no lower bound.
    ts_to: end timestamp (ISO 8601, inclusive), empty for no upper bound.
    candidate_k: internal fetch multiplier (default 10x top_k for good recall).

Returns:
    list[SearchHit]: filtered results sorted by score.
)doc")

        .def("index_capacity", &logosdb::DB::index_capacity, "Current HNSW slot capacity.")

        .def("count", &logosdb::DB::count, "Total row count including tombstoned rows.")

        .def("count_live", &logosdb::DB::count_live, "Live row count (total minus tombstoned).")
        .def("live_ids", &logosdb::DB::live_ids, "Ids of live rows (tombstones omitted).")

        .def("sync",
             &logosdb::DB::sync,
             "Flush WAL, persist HNSW index, and fsync vector + metadata stores.")

        .def(
            "stats",
            [](const logosdb::DB& self)
            {
                logosdb_stats_t s = self.get_stats();
                py::dict d;
                d["rows_total"] = s.rows_total;
                d["rows_live"] = s.rows_live;
                d["tombstones"] = s.tombstones;
                d["index_elements"] = s.index_elements;
                d["wal_pending"] = s.wal_pending;
                d["distance_metric"] = s.distance_metric;
                d["storage_dtype"] = s.storage_dtype;
                d["put_success"] = s.put_success;
                d["put_failed"] = s.put_failed;
                d["put_batch_success"] = s.put_batch_success;
                d["put_batch_failed"] = s.put_batch_failed;
                d["search_success"] = s.search_success;
                d["search_failed"] = s.search_failed;
                d["search_ts_success"] = s.search_ts_success;
                d["search_ts_failed"] = s.search_ts_failed;
                d["delete_success"] = s.delete_success;
                d["delete_failed"] = s.delete_failed;
                d["update_success"] = s.update_success;
                d["update_failed"] = s.update_failed;
                d["sync_calls"] = s.sync_calls;
                d["ef_search"] = s.ef_search;
                d["index_capacity"] = s.index_capacity;
                d["max_capacity"] = s.max_capacity;
                d["grow_events"] = s.grow_events;
                d["last_grow_ms"] = s.last_grow_ms;
                d["tombstone_ratio"] = s.tombstone_ratio;
                d["compact_hint"] = s.compact_hint != 0;
                return d;
            },
            "Operation counters and store health fields.")

        .def_property_readonly("dim", &logosdb::DB::dim, "Vector dimensionality.")

        .def(
            "raw_vectors",
            [](py::object self)
            {
                auto& db = self.cast<logosdb::DB&>();
                size_t n = 0;
                int d = 0;
                // raw_vectors now returns a vector<float> (handles quantized storage)
                std::vector<float> data = db.raw_vectors(n, d);
                if (data.empty() || n == 0)
                {
                    // Empty array (0 rows × d cols).
                    return py::array_t<float>(std::vector<py::ssize_t>{0, (py::ssize_t)d});
                }
                // Return a numpy array. This copies the data (required because
                // data is a local vector that will be destroyed).
                std::vector<py::ssize_t> shape = {(py::ssize_t)n, (py::ssize_t)d};
                py::array_t<float> arr(shape, data.data());
                // Mark as read-only.
                py::detail::array_proxy(arr.ptr())->flags &=
                    ~py::detail::npy_api::NPY_ARRAY_WRITEABLE_;
                return arr;
            },
            R"doc(Return a read-only (n_rows, dim) numpy array copy of the vector store.

The returned array is a COPY of the vector data. For reduced-precision
storage (float16/int8), vectors are dequantized to float32 before return.
This is safe to read but should NOT be modified.
)doc")

        .def("__len__", &logosdb::DB::count_live)

        .def("__repr__",
             [](const logosdb::DB& db)
             {
                 return "DB(dim=" + std::to_string(db.dim()) +
                        ", count=" + std::to_string(db.count()) +
                        ", count_live=" + std::to_string(db.count_live()) + ")";
             });
}
