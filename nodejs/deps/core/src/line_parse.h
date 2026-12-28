#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace logosdb::internal
{

struct MetaLine
{
    bool tombstone = false;
    uint64_t del_id = 0;
    bool replace = false;
    uint64_t rep_id = 0;
    std::string text;
    std::string timestamp;
    bool ignored = false; /* malformed: caller skips */
};

MetaLine parse_meta_jsonl_line(std::string_view line); /* never throws */

struct NdjsonLine
{
    bool ok = false;
    std::string error;
    std::vector<float> vector;
    std::string text;
    std::string timestamp;
};

NdjsonLine parse_ndjson_line(std::string_view line, int dim); /* never throws */

}  // namespace logosdb::internal