#include "line_parse.h"

#include <cstring>
#include <nlohmann/json.hpp>

namespace logosdb::internal
{
namespace
{
constexpr const char BASE64_ALPHABET[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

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

using json = nlohmann::json;

MetaLine parse_meta_jsonl_line(std::string_view line)
{
    MetaLine out;
    if (line.empty())
    {
        out.ignored = true;
        return out;
    }
    try
    {
        auto j = json::parse(line);
        if (!j.is_object())
        {
            out.ignored = true;
            return out;
        }
        if (j.contains("op") && j["op"] == "del" && j.contains("id"))
        {
            out.tombstone = true;
            out.del_id = j["id"].get<uint64_t>();
            return out;
        }
        if (j.contains("op") && j["op"] == "rep" && j.contains("id"))
        {
            out.replace = true;
            out.rep_id = j["id"].get<uint64_t>();
            if (j.contains("text"))
                out.text = j["text"].get<std::string>();
            if (j.contains("ts"))
                out.timestamp = j["ts"].get<std::string>();
            return out;
        }
        if (j.contains("text"))
            out.text = j["text"].get<std::string>();
        if (j.contains("ts"))
            out.timestamp = j["ts"].get<std::string>();
    }
    catch (const json::exception&)
    {
        out.ignored = true;
    }
    return out;
}

NdjsonLine parse_ndjson_line(std::string_view line, int dim)
{
    NdjsonLine out;
    if (dim <= 0)
    {
        out.error = "invalid dim";
        return out;
    }
    if (line.empty())
    {
        out.error = "empty line";
        return out;
    }
    try
    {
        auto j = json::parse(line);
        if (!j.contains("vector") || !j["vector"].is_string())
        {
            out.error = "missing or non-string 'vector' field";
            return out;
        }
        std::string b64 = j["vector"].get<std::string>();
        std::string ebuf;
        if (!base64_decode_floats(b64, dim, out.vector, ebuf))
        {
            out.error = ebuf;
            return out;
        }
        out.text = j.value("text", std::string{});
        out.timestamp = j.value("timestamp", std::string{});
        out.ok = true;
    }
    catch (const json::exception& e)
    {
        out.error = std::string("parse error: ") + e.what();
    }
    return out;
}

}  // namespace logosdb::internal