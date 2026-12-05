// Where the model's files come from.
//
// A model source is either a directory (the MTPLX pack as downloaded) or a pack: one file with the
// model's files laid end to end and an index at the end. A distributable inkspeed is the launcher
// (src/stub.cpp) with such a pack appended, so the same file is both the program and its weights.
//
// Pack layout (written by tools/mkdist.py):
//   [anything: the launcher] [file data, each 16 KiB aligned] [index JSON] [trailer]
//   trailer (24 bytes): u64 index offset, u64 index size, "INKPACK1"
//   index: {"version": 1, "runtime_id": "...", "files": {"name": {"offset": o, "size": n}}}
//   with offsets from the start of the whole file.
#pragma once
#include <cstdint>
#include <memory>
#include <string>

#include "mlx/io/load.h"
#include "pack.h"

namespace inkling {

namespace mx = mlx::core;

struct FileSlice {
  int fd = -1;  // owned by the source; stays open for the life of the process
  uint64_t offset = 0, size = 0;
  std::string label;
};

class ModelFiles {
 public:
  // The source named by a path (directory or pack), opened once and kept.
  static ModelFiles& at(const std::string& path);

  bool exists(const std::string& name) const;
  FileSlice slice(const std::string& name) const;  // throws if missing
  std::string text(const std::string& name) const;
  std::shared_ptr<mx::io::Reader> reader(const std::string& name) const;
  bool packed() const { return packed_; }

  struct Impl;
  explicit ModelFiles(const std::string& path);
  ~ModelFiles();

 private:
  std::unique_ptr<Impl> impl_;
  bool packed_ = false;
};

}  // namespace inkling
