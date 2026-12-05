#include "files.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

namespace inkling {

using json = nlohmann::json;

static void pread_all(int fd, char* dst, size_t n, uint64_t off, const std::string& label) {
  while (n) {
    ssize_t r = ::pread(fd, dst, std::min<size_t>(n, 1ull << 30), off);
    if (r <= 0) throw std::runtime_error("read failed: " + label);
    dst += r, n -= r, off += r;
  }
}

namespace {

// A window [offset, offset + size) of a file, read with pread; large reads are split across
// threads (what MLX's own file reader does), since a load is one read per tensor.
class SliceReader : public mx::io::Reader {
 public:
  explicit SliceReader(FileSlice s) : s_(std::move(s)) {}
  bool is_open() const override { return s_.fd >= 0; }
  bool good() const override { return is_open(); }
  size_t tell() override { return pos_; }
  void seek(int64_t off, std::ios_base::seekdir way) override {
    if (way == std::ios_base::beg) pos_ = off;
    else if (way == std::ios_base::end) pos_ = s_.size + off;
    else pos_ += off;
  }
  void read(char* data, size_t n) override {
    read(data, n, pos_);
    pos_ += n;
  }
  void read(char* data, size_t n, size_t offset) override {
    if (offset + n > s_.size) throw std::runtime_error("read past the end of " + s_.label);
    constexpr size_t piece = 32ull << 20;
    if (n <= piece) return pread_all(s_.fd, data, n, s_.offset + offset, s_.label);
    size_t pieces = (n + piece - 1) / piece;
    size_t nt = std::min<size_t>(pieces, 8);
    std::vector<std::thread> ts;
    std::exception_ptr err;
    std::mutex mu;
    for (size_t t = 0; t < nt; ++t)
      ts.emplace_back([&, t] {
        try {
          for (size_t p = t; p < pieces; p += nt) {
            size_t b = p * piece, len = std::min(piece, n - b);
            pread_all(s_.fd, data + b, len, s_.offset + offset + b, s_.label);
          }
        } catch (...) {
          std::lock_guard<std::mutex> g(mu);
          err = std::current_exception();
        }
      });
    for (auto& t : ts) t.join();
    if (err) std::rethrow_exception(err);
  }
  std::string label() const override { return s_.label; }

 private:
  FileSlice s_;
  size_t pos_ = 0;
};

}  // namespace

struct ModelFiles::Impl {
  std::string path;
  int pack_fd = -1;
  std::map<std::string, std::pair<uint64_t, uint64_t>> entries;  // pack: name -> (offset, size)
  mutable std::mutex mu;
  mutable std::map<std::string, int> dir_fds;  // directory: files opened so far
};

ModelFiles::ModelFiles(const std::string& path) : impl_(std::make_unique<Impl>()) {
  impl_->path = path;
  struct stat st;
  if (stat(path.c_str(), &st) != 0) throw std::runtime_error("model not found: " + path);
  if (S_ISDIR(st.st_mode)) return;
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("cannot open " + path);
  auto idx = read_pack_index(fd);
  if (idx.empty()) {
    close(fd);
    throw std::runtime_error(path + " is neither a model directory nor an inkspeed pack");
  }
  impl_->pack_fd = fd;
  json j = json::parse(idx);  // (named: a temporary would die before the loop body runs)
  for (auto& [name, e] : j["files"].items())
    impl_->entries[name] = {e["offset"].get<uint64_t>(), e["size"].get<uint64_t>()};
  packed_ = true;
}

ModelFiles::~ModelFiles() = default;  // descriptors stay open: slices hand them out

ModelFiles& ModelFiles::at(const std::string& path) {
  static std::mutex mu;
  static std::map<std::string, std::unique_ptr<ModelFiles>> open;
  std::lock_guard<std::mutex> g(mu);
  auto& p = open[path];
  if (!p) p = std::make_unique<ModelFiles>(path);
  return *p;
}

bool ModelFiles::exists(const std::string& name) const {
  if (packed_) return impl_->entries.count(name) > 0;
  struct stat st;
  return stat((impl_->path + "/" + name).c_str(), &st) == 0;
}

FileSlice ModelFiles::slice(const std::string& name) const {
  if (packed_) {
    auto it = impl_->entries.find(name);
    if (it == impl_->entries.end())
      throw std::runtime_error("the pack " + impl_->path + " has no " + name);
    return {impl_->pack_fd, it->second.first, it->second.second, name + " (packed)"};
  }
  std::lock_guard<std::mutex> g(impl_->mu);
  std::string p = impl_->path + "/" + name;
  int& fd = impl_->dir_fds[name];
  if (fd <= 0) {
    fd = open(p.c_str(), O_RDONLY);
    if (fd < 0) {
      impl_->dir_fds.erase(name);
      throw std::runtime_error("cannot open " + p);
    }
  }
  struct stat st;
  fstat(fd, &st);
  return {fd, 0, static_cast<uint64_t>(st.st_size), p};
}

std::string ModelFiles::text(const std::string& name) const {
  auto s = slice(name);
  std::string out(s.size, '\0');
  pread_all(s.fd, out.data(), s.size, s.offset, s.label);
  return out;
}

std::shared_ptr<mx::io::Reader> ModelFiles::reader(const std::string& name) const {
  return std::make_shared<SliceReader>(slice(name));
}

}  // namespace inkling
