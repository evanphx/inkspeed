// The pack trailer (see files.h); header-only so the launcher (stub.cpp) needs no MLX.
#pragma once
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <string>

namespace inkling {

// The index JSON of a pack, or an empty string if the file isn't one.
inline std::string read_pack_index(int fd) {
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < 24) return {};
  char tr[24];
  if (::pread(fd, tr, 24, st.st_size - 24) != 24 || std::memcmp(tr + 16, "INKPACK1", 8) != 0)
    return {};
  uint64_t off, size;
  std::memcpy(&off, tr, 8);
  std::memcpy(&size, tr + 8, 8);
  if (off + size + 24 != static_cast<uint64_t>(st.st_size)) return {};
  std::string idx(size, '\0');
  if (::pread(fd, idx.data(), size, off) != static_cast<ssize_t>(size)) return {};
  return idx;
}

}  // namespace inkling
