cmake_minimum_required(VERSION 3.15)
project(logosdb VERSION 1.16.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(LOGOSDB_BUILD_TOOLS  "Build CLI and benchmark tools" ON)
option(LOGOSDB_BUILD_TESTS  "Build unit tests"              ON)
option(LOGOSDB_BUILD_PYTHON "Build Python bindings (pybind11)" OFF)

# hnswlib and nlohmann/json are header-only
add_library(hnswlib INTERFACE)
target_include_directories(hnswlib INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)

add_library(nlohmann_json INTERFACE)
target_include_directories(nlohmann_json INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)

# Core library
add_library(logosdb
    src/logosdb.cpp
    src/line_parse.cpp
    src/storage.cpp
    src/metadata.cpp
    src/hnsw_index.cpp
    src/wal.cpp
    src/key_store.cpp
    src/payload_store.cpp
    src/platform.cpp
)
target_include_directories(logosdb PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(logosdb PRIVATE hnswlib nlohmann_json)

# Position-independent code is required when the static library is linked
# into a shared object (the Python extension is a .so).
set_target_properties(logosdb PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(APPLE)
    # No extra link flags needed for mmap on macOS
elseif(UNIX)
    target_link_libraries(logosdb PRIVATE pthread)
endif()

set(LOGOSDB_SANITIZE "" CACHE STRING "Sanitizers for logosdb and dependents, e.g. address,undefined. Empty disables.")
if(LOGOSDB_SANITIZE)
    target_compile_options(logosdb PUBLIC
        -fsanitize=${LOGOSDB_SANITIZE}
        -fno-omit-frame-pointer
        -fno-sanitize-recover=address,undefined)
    target_link_options(logosdb PUBLIC -fsanitize=${LOGOSDB_SANITIZE})
    # Vendored hnswlib (header-only templates in this TU): no ASan/UBSan here; rest of logosdb stays sanitized.
    set(_hnsw_san_off "")
    if(LOGOSDB_SANITIZE MATCHES "address")
        list(APPEND _hnsw_san_off "address")
    endif()
    if(LOGOSDB_SANITIZE MATCHES "undefined")
        list(APPEND _hnsw_san_off "undefined")
    endif()
    if(_hnsw_san_off)
        string(REPLACE ";" "," _hnsw_san_csv "${_hnsw_san_off}")
        set_source_files_properties(src/hnsw_index.cpp PROPERTIES
            COMPILE_OPTIONS "-fno-sanitize=${_hnsw_san_csv}")
    endif()
endif()

if(LOGOSDB_BUILD_TOOLS)
    add_executable(logosdb-cli tools/logosdb-cli.cpp)
    target_link_libraries(logosdb-cli PRIVATE logosdb)

    add_executable(logosdb-bench tools/logosdb-bench.cpp)
    target_link_libraries(logosdb-bench PRIVATE logosdb)
endif()

if(LOGOSDB_BUILD_TESTS)
    find_package(Threads REQUIRED)
    # Single-header doctest is vendored in tests/
    # Stress suite ("stress") is excluded by default; run with:
    #   ./logosdb-test --test-suite=stress
    add_executable(logosdb-test tests/test_doctest.cpp tests/test_stress.cpp)
    target_include_directories(logosdb-test PRIVATE tests)
    target_link_libraries(logosdb-test PRIVATE logosdb Threads::Threads)

    enable_testing()
    add_test(NAME logosdb_doctest COMMAND logosdb-test --test-suite-exclude=stress)
endif()

option(LOGOSDB_BUILD_FUZZ "Build libFuzzer harness for JSON metadata parsing (Clang, Linux)" OFF)
if(LOGOSDB_BUILD_FUZZ)
    if(APPLE)
        message(
            WARNING
                "LOGOSDB_BUILD_FUZZ skipped: Apple Clang does not ship libFuzzer here. Use Linux + Clang (see CI)."
        )
    else()
        set(_fuzz_flags -fsanitize=fuzzer-no-link,address -O1 -g)
        set(_fuzz_link -fsanitize=fuzzer,address)
        add_executable(logosdb-fuzz-jsonl tools/fuzz_jsonl_metadata.cpp)
        target_link_libraries(logosdb-fuzz-jsonl PRIVATE nlohmann_json)
        target_compile_options(logosdb-fuzz-jsonl PRIVATE ${_fuzz_flags})
        target_link_options(logosdb-fuzz-jsonl PRIVATE ${_fuzz_link})

        macro(add_logosdb_fuzz name src)
            add_executable(${name} ${src})
            target_link_libraries(${name} PRIVATE logosdb)
            target_compile_options(${name} PRIVATE ${_fuzz_flags})
            target_link_options(${name} PRIVATE ${_fuzz_link})
        endmacro()
        add_logosdb_fuzz(logosdb-fuzz-ndjson tools/fuzz_ndjson_line.cpp)
        add_logosdb_fuzz(logosdb-fuzz-meta tools/fuzz_meta_jsonl_line.cpp)
        add_logosdb_fuzz(logosdb-fuzz-filter tools/fuzz_id_filter.cpp)
        add_logosdb_fuzz(logosdb-fuzz-vectors-header tools/fuzz_vectors_header.cpp)
    endif()
endif()

if(LOGOSDB_BUILD_PYTHON)
    # Discover Python and pybind11. When built by scikit-build-core,
    # pybind11 is provided via the build isolation environment.
    set(PYBIND11_FINDPYTHON ON)
    find_package(pybind11 CONFIG REQUIRED)

    pybind11_add_module(_core MODULE python/src/bindings.cpp)
    target_link_libraries(_core PRIVATE logosdb)
    target_compile_definitions(_core PRIVATE
        LOGOSDB_PY_VERSION="${PROJECT_VERSION}"
    )

    # Install the extension module inside the `logosdb` package directory
    # so it is importable as `logosdb._core`.
    install(TARGETS _core LIBRARY DESTINATION logosdb)
endif()
