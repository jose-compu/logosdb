#pragma once

#include <logosdb/logosdb.h>

#include <cstdint>
#include <string>
#include <vector>

namespace logosdb
{
namespace internal
{

struct PayloadHeader
{
    uint32_t magic = 0x504C4F47;  // "LOGP" in little-endian
    uint32_t version = 1;
    uint64_t n_rows = 0;
};

static_assert(sizeof(PayloadHeader) == 16, "PayloadHeader must be 16 bytes");
static_assert(sizeof(logosdb_payload_t) == 24, "logosdb_payload_t must be 24 bytes");

// Optional fixed-record sidecar (payload.bin) indexed by row id.
// Absent file means no payload predicate and old databases open unchanged.
// Writes use durable temp + fsync + rename.
class PayloadStore
{
  public:
    PayloadStore() = default;
    ~PayloadStore() = default;

    PayloadStore(const PayloadStore&) = delete;
    PayloadStore& operator=(const PayloadStore&) = delete;

    bool open(const std::string& path, std::string& err);
    void close();

    bool exists() const { return exists_; }
    size_t size() const { return records_.size(); }

    // Set payload for row id with durable temp + fsync + rename.
    bool set(uint64_t id, const logosdb_payload_t& payload, std::string& err);

    // Batch set payloads with a single durable temp + fsync + rename.
    bool
    set_batch(const uint64_t* ids, const logosdb_payload_t* payloads, size_t n, std::string& err);

    // O(1) pointer lookup for HNSW hot-path integer predicate (no allocations).
    const logosdb_payload_t* get_ptr(uint64_t id) const
    {
        return (id < records_.size()) ? &records_[static_cast<size_t>(id)] : nullptr;
    }

  private:
    bool write_durable(std::string& err);

    std::string path_;
    bool exists_ = false;
    std::vector<logosdb_payload_t> records_;
};

}  // namespace internal
}  // namespace logosdb
