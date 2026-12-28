#include "key_store.h"

#include <fcntl.h>
#include <sys/stat.h>

#include <cerrno>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace logosdb
{
namespace internal
{

using json = nlohmann::json;

KeyStore::~KeyStore()
{
    close();
}

bool KeyStore::open(const std::string& path,
                    const std::function<bool(uint64_t)>& is_live,
                    std::string& err)
{
    close();
    path_ = path;

    struct stat st;
    if (::stat(path.c_str(), &st) != 0)
    {
        if (errno == ENOENT)
        {
            exists_ = false;
            return true;
        }
        err = std::string("stat keys: ") + strerror(errno);
        return false;
    }

    exists_ = true;
    std::ifstream in(path);
    if (!in.good())
    {
        err = std::string("open keys for read: ") + strerror(errno);
        return false;
    }

    std::string line;
    while (std::getline(in, line))
    {
        if (line.empty())
            continue;
        try
        {
            auto j = json::parse(line);
            if (!j.is_object() || !j.contains("op") || !j.contains("key") || !j["key"].is_string())
                continue;
            const std::string op = j["op"].get<std::string>();
            const std::string key = j["key"].get<std::string>();
            if (op == "set" && j.contains("id") && j["id"].is_number_unsigned())
            {
                const uint64_t id = j["id"].get<uint64_t>();
                auto old_k = key_to_id_.find(key);
                if (old_k != key_to_id_.end())
                {
                    id_to_key_.erase(old_k->second);
                }
                auto old_i = id_to_key_.find(id);
                if (old_i != id_to_key_.end())
                {
                    key_to_id_.erase(old_i->second);
                }
                key_to_id_[key] = id;
                id_to_key_[id] = key;
            }
            else if (op == "del")
            {
                auto it = key_to_id_.find(key);
                if (it != key_to_id_.end())
                {
                    id_to_key_.erase(it->second);
                    key_to_id_.erase(it);
                }
            }
        }
        catch (const json::exception&)
        {
            continue;
        }
    }

    if (is_live)
    {
        for (auto it = key_to_id_.begin(); it != key_to_id_.end();)
        {
            if (!is_live(it->second))
            {
                id_to_key_.erase(it->second);
                it = key_to_id_.erase(it);
            }
            else
            {
                ++it;
            }
        }
    }

    return true;
}

void KeyStore::close()
{
    if (fd_ >= 0)
    {
#ifdef _WIN32
        _close(fd_);
#else
        ::close(fd_);
#endif
        fd_ = -1;
    }
    key_to_id_.clear();
    id_to_key_.clear();
    path_.clear();
    exists_ = false;
}

bool KeyStore::find(const std::string& key, uint64_t& out_id) const
{
    auto it = key_to_id_.find(key);
    if (it == key_to_id_.end())
        return false;
    out_id = it->second;
    return true;
}

bool KeyStore::find_key(uint64_t id, std::string& out_key) const
{
    auto it = id_to_key_.find(id);
    if (it == id_to_key_.end())
        return false;
    out_key = it->second;
    return true;
}

bool KeyStore::ensure_open_for_write(std::string& err)
{
    if (fd_ >= 0)
        return true;
    if (path_.empty())
    {
        err = "key store not initialized";
        return false;
    }
#ifdef _WIN32
    int flags = O_RDWR | O_CREAT | O_APPEND | O_BINARY;
#else
    int flags = O_RDWR | O_CREAT | O_APPEND;
#endif
    fd_ = ::open(path_.c_str(), flags, 0644);
    if (fd_ < 0)
    {
        err = std::string("open keys: ") + strerror(errno);
        return false;
    }
    exists_ = true;
    return true;
}

bool KeyStore::append_line_durable(const std::string& line, std::string& err)
{
    if (!ensure_open_for_write(err))
        return false;
#ifdef _WIN32
    int w = _write(fd_, line.data(), static_cast<unsigned int>(line.size()));
    if (w != static_cast<int>(line.size()))
    {
#else
    ssize_t w = ::write(fd_, line.data(), line.size());
    if (w != static_cast<ssize_t>(line.size()))
    {
#endif
        err = std::string("write keys: ") + strerror(errno);
        return false;
    }
    return sync(err);
}

bool KeyStore::set(const std::string& key, uint64_t id, std::string& err)
{
    json j;
    j["op"] = "set";
    j["key"] = key;
    j["id"] = id;
    if (!append_line_durable(j.dump() + "\n", err))
        return false;

    auto old_k = key_to_id_.find(key);
    if (old_k != key_to_id_.end())
        id_to_key_.erase(old_k->second);
    auto old_i = id_to_key_.find(id);
    if (old_i != id_to_key_.end())
        key_to_id_.erase(old_i->second);
    key_to_id_[key] = id;
    id_to_key_[id] = key;
    return true;
}

bool KeyStore::erase_key(const std::string& key, std::string& err)
{
    auto it = key_to_id_.find(key);
    if (it == key_to_id_.end())
        return true;

    json j;
    j["op"] = "del";
    j["key"] = key;
    if (!append_line_durable(j.dump() + "\n", err))
        return false;

    id_to_key_.erase(it->second);
    key_to_id_.erase(it);
    return true;
}

bool KeyStore::erase_id(uint64_t id, std::string& err)
{
    auto it = id_to_key_.find(id);
    if (it == id_to_key_.end())
        return true;
    std::string key = it->second;
    return erase_key(key, err);
}

bool KeyStore::sync(std::string& err)
{
    if (fd_ < 0)
        return true;
#ifdef _WIN32
    if (_commit(fd_) != 0)
    {
#else
    if (::fsync(fd_) != 0)
    {
#endif
        err = std::string("fsync keys: ") + strerror(errno);
        return false;
    }
    return true;
}

}  // namespace internal
}  // namespace logosdb
