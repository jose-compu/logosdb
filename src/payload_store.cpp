#include "payload_store.h"

#include <fcntl.h>
#include <sys/stat.h>

#include <cerrno>
#include <cstdio>
#include <cstring>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace logosdb
{
namespace internal
{

static constexpr uint32_t PAYLOAD_MAGIC = 0x504C4F47;
static constexpr uint32_t PAYLOAD_VERSION = 1;

static bool write_all_fd(int fd, const void* buf, size_t len, std::string& err)
{
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t remaining = len;
    while (remaining > 0)
    {
#ifdef _WIN32
        int w = _write(fd, p, static_cast<unsigned int>(remaining));
#else
        ssize_t w = ::write(fd, p, remaining);
#endif
        if (w <= 0)
        {
            if (w < 0 && errno == EINTR)
                continue;
            err = std::string("payload write: ") + strerror(errno);
            return false;
        }
        p += w;
        remaining -= static_cast<size_t>(w);
    }
    return true;
}

static bool read_all_fd(int fd, void* buf, size_t len, std::string& err)
{
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t remaining = len;
    while (remaining > 0)
    {
#ifdef _WIN32
        int r = _read(fd, p, static_cast<unsigned int>(remaining));
#else
        ssize_t r = ::read(fd, p, remaining);
#endif
        if (r < 0)
        {
            if (errno == EINTR)
                continue;
            err = std::string("payload read: ") + strerror(errno);
            return false;
        }
        if (r == 0)
        {
            err = "payload: unexpected EOF";
            return false;
        }
        p += r;
        remaining -= static_cast<size_t>(r);
    }
    return true;
}

bool PayloadStore::open(const std::string& path, std::string& err)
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
        err = std::string("stat payload.bin: ") + strerror(errno);
        return false;
    }

#ifdef _WIN32
    int fd = ::open(path.c_str(), O_RDONLY | O_BINARY);
#else
    int fd = ::open(path.c_str(), O_RDONLY);
#endif
    if (fd < 0)
    {
        err = std::string("open payload.bin: ") + strerror(errno);
        return false;
    }

    PayloadHeader hdr{};
    if (!read_all_fd(fd, &hdr, sizeof(hdr), err))
    {
#ifdef _WIN32
        _close(fd);
#else
        ::close(fd);
#endif
        return false;
    }

    if (hdr.magic != PAYLOAD_MAGIC)
    {
#ifdef _WIN32
        _close(fd);
#else
        ::close(fd);
#endif
        err = "payload.bin: bad magic";
        return false;
    }
    if (hdr.version != PAYLOAD_VERSION)
    {
#ifdef _WIN32
        _close(fd);
#else
        ::close(fd);
#endif
        err = "payload.bin: unsupported version";
        return false;
    }

    const uint64_t expected_bytes = sizeof(PayloadHeader) + hdr.n_rows * sizeof(logosdb_payload_t);
    if (static_cast<uint64_t>(st.st_size) < expected_bytes)
    {
#ifdef _WIN32
        _close(fd);
#else
        ::close(fd);
#endif
        err = "payload.bin: truncated file";
        return false;
    }

    records_.resize(static_cast<size_t>(hdr.n_rows));
    if (hdr.n_rows > 0)
    {
        if (!read_all_fd(fd,
                         records_.data(),
                         static_cast<size_t>(hdr.n_rows) * sizeof(logosdb_payload_t),
                         err))
        {
#ifdef _WIN32
            _close(fd);
#else
            ::close(fd);
#endif
            records_.clear();
            return false;
        }
    }

#ifdef _WIN32
    _close(fd);
#else
    ::close(fd);
#endif
    exists_ = true;
    return true;
}

void PayloadStore::close()
{
    records_.clear();
    path_.clear();
    exists_ = false;
}

bool PayloadStore::write_durable(std::string& err)
{
    if (path_.empty())
    {
        err = "payload store not initialized";
        return false;
    }
    const std::string tmp_path = path_ + ".tmp";
#ifdef _WIN32
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_BINARY, 0644);
#else
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
#endif
    if (fd < 0)
    {
        err = std::string("open payload.bin.tmp: ") + strerror(errno);
        return false;
    }

    PayloadHeader hdr{};
    hdr.magic = PAYLOAD_MAGIC;
    hdr.version = PAYLOAD_VERSION;
    hdr.n_rows = static_cast<uint64_t>(records_.size());

    bool ok = write_all_fd(fd, &hdr, sizeof(hdr), err);
    if (ok && !records_.empty())
    {
        ok = write_all_fd(fd, records_.data(), records_.size() * sizeof(logosdb_payload_t), err);
    }
    if (ok)
    {
#ifdef _WIN32
        if (_commit(fd) != 0)
#else
        if (::fsync(fd) != 0)
#endif
        {
            err = std::string("fsync payload.bin.tmp: ") + strerror(errno);
            ok = false;
        }
    }
#ifdef _WIN32
    _close(fd);
#else
    ::close(fd);
#endif

    if (!ok)
    {
        std::remove(tmp_path.c_str());
        return false;
    }

    if (std::rename(tmp_path.c_str(), path_.c_str()) != 0)
    {
        err = std::string("rename payload.bin: ") + strerror(errno);
        std::remove(tmp_path.c_str());
        return false;
    }

    exists_ = true;
    return true;
}

bool PayloadStore::set(uint64_t id, const logosdb_payload_t& payload, std::string& err)
{
    const size_t idx = static_cast<size_t>(id);
    const size_t prev_size = records_.size();
    logosdb_payload_t prev_val{};
    bool had_prev = idx < prev_size;
    if (had_prev)
        prev_val = records_[idx];

    if (idx >= records_.size())
    {
        records_.resize(idx + 1, logosdb_payload_t{});
    }

    logosdb_payload_t clean = payload;
    clean.flags = static_cast<uint8_t>(clean.flags | LOGOSDB_PAYLOAD_FLAG_PRESENT);
    std::memset(clean.reserved, 0, sizeof(clean.reserved));
    records_[idx] = clean;

    if (!write_durable(err))
    {
        if (had_prev)
            records_[idx] = prev_val;
        else
            records_.resize(prev_size);
        return false;
    }
    return true;
}

bool PayloadStore::set_batch(const uint64_t* ids,
                             const logosdb_payload_t* payloads,
                             size_t n,
                             std::string& err)
{
    if (n == 0)
        return true;
    std::vector<logosdb_payload_t> backup = records_;
    uint64_t max_id = 0;
    for (size_t i = 0; i < n; ++i)
    {
        if (ids[i] > max_id)
            max_id = ids[i];
    }
    if (static_cast<size_t>(max_id) >= records_.size())
    {
        records_.resize(static_cast<size_t>(max_id) + 1, logosdb_payload_t{});
    }
    for (size_t i = 0; i < n; ++i)
    {
        logosdb_payload_t clean = payloads[i];
        clean.flags = static_cast<uint8_t>(clean.flags | LOGOSDB_PAYLOAD_FLAG_PRESENT);
        std::memset(clean.reserved, 0, sizeof(clean.reserved));
        records_[static_cast<size_t>(ids[i])] = clean;
    }
    if (!write_durable(err))
    {
        records_ = std::move(backup);
        return false;
    }
    return true;
}

}  // namespace internal
}  // namespace logosdb
