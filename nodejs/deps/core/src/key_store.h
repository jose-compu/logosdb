#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>

namespace logosdb
{
namespace internal
{

static constexpr size_t KEY_STORE_MAX_KEY_BYTES = 1024;

// Optional append-only JSONL sidecar mapping external string keys <-> row ids.
// Created lazily on first set() so databases without keys have no extra file.
// Experimental: on-disk format may change before 2.0.0.
class KeyStore
{
  public:
    KeyStore() = default;
    ~KeyStore();

    KeyStore(const KeyStore&) = delete;
    KeyStore& operator=(const KeyStore&) = delete;

    // Open if keys.jsonl exists; if absent, succeeds in lazy mode.
    // is_live filters out stale ids (out of range or tombstoned).
    bool
    open(const std::string& path, const std::function<bool(uint64_t)>& is_live, std::string& err);
    void close();

    bool exists() const { return exists_; }
    size_t size() const { return key_to_id_.size(); }

    bool find(const std::string& key, uint64_t& out_id) const;
    bool find_key(uint64_t id, std::string& out_key) const;

    bool set(const std::string& key, uint64_t id, std::string& err);
    bool erase_key(const std::string& key, std::string& err);
    bool erase_id(uint64_t id, std::string& err);

    bool sync(std::string& err);

  private:
    bool ensure_open_for_write(std::string& err);
    bool append_line_durable(const std::string& line, std::string& err);

    std::string path_;
    int fd_ = -1;
    bool exists_ = false;
    std::unordered_map<std::string, uint64_t> key_to_id_;
    std::unordered_map<uint64_t, std::string> id_to_key_;
};

}  // namespace internal
}  // namespace logosdb
