// The launcher of a distributable inkspeed: one file holding this program, the inkspeed runtime
// (the inkspeed binary, MLX's libraries and Metal kernels) and the model's weights (see files.h).
//
// The runtime (~200 MB) is unpacked once into a cache directory keyed by its hash
// (~/Library/Caches/inkspeed/<id>, or $INKSPEED_CACHE_DIR/<id>) and run from there with
// INKSPEED_LAUNCHER pointing back at this file. When the weights are packed too (mkdist.py
// --weights), inkspeed reads them from this file in place; otherwise it finds them as usual
// (-m, ./inkling2-mini, next to this file: see main.cpp).
//
// This program links nothing but the C++ runtime, so it starts on any Apple Silicon Mac.
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <sys/stat.h>
#include <unistd.h>

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "pack.h"

using json = nlohmann::json;

static std::string self_path() {
  uint32_t n = 0;
  _NSGetExecutablePath(nullptr, &n);
  std::string p(n, '\0');
  if (_NSGetExecutablePath(p.data(), &n) != 0) return {};
  char real[PATH_MAX];
  return realpath(p.c_str(), real) ? real : p.c_str();
}

static bool mkdirs(const std::string& p) {
  for (size_t i = 1; i <= p.size(); ++i)
    if (i == p.size() || p[i] == '/') {
      std::string d = p.substr(0, i);
      if (mkdir(d.c_str(), 0755) != 0 && errno != EEXIST) return false;
    }
  return true;
}

static bool copy_out(int fd, uint64_t off, uint64_t size, const std::string& dst, mode_t mode) {
  int out = open(dst.c_str(), O_WRONLY | O_CREAT | O_TRUNC, mode);
  if (out < 0) return false;
  std::vector<char> buf(8 << 20);
  while (size) {
    ssize_t r = pread(fd, buf.data(), std::min<uint64_t>(size, buf.size()), off);
    if (r <= 0 || write(out, buf.data(), r) != r) {
      close(out);
      return false;
    }
    off += r, size -= r;
  }
  return close(out) == 0;
}

int main(int argc, char** argv) {
  std::string self = self_path();
  int fd = open(self.c_str(), O_RDONLY);
  std::string idx = fd >= 0 ? inkling::read_pack_index(fd) : std::string();
  if (idx.empty()) {
    fprintf(stderr, "inkspeed: %s carries no model (build one with tools/mkdist.py)\n", self.c_str());
    return 2;
  }
  json j = json::parse(idx);
  std::string id = j.at("runtime_id");

  std::string root;
  if (const char* c = std::getenv("INKSPEED_CACHE_DIR")) root = c;
  else root = std::string(std::getenv("HOME") ? std::getenv("HOME") : "/tmp") + "/Library/Caches/inkspeed";
  std::string dir = root + "/" + id, exe = dir + "/inkspeed";

  struct stat st;
  if (stat(exe.c_str(), &st) != 0) {
    // Unpack into a private directory and rename it into place, so a concurrent first run or an
    // interrupted one never leaves a partial runtime behind.
    std::string tmp = dir + ".tmp." + std::to_string(getpid());
    if (!mkdirs(tmp)) {
      fprintf(stderr, "inkspeed: cannot create %s\n", tmp.c_str());
      return 1;
    }
    fprintf(stderr, "[inkspeed] unpacking the runtime into %s (first run only)\n", dir.c_str());
    const std::string pre = "runtime/";
    for (auto& [name, e] : j.at("files").items()) {
      if (name.rfind(pre, 0) != 0) continue;
      std::string base = name.substr(pre.size());
      mode_t mode = base.find(".metallib") != std::string::npos ? 0644 : 0755;
      if (!copy_out(fd, e["offset"], e["size"], tmp + "/" + base, mode)) {
        fprintf(stderr, "inkspeed: cannot write %s/%s\n", tmp.c_str(), base.c_str());
        return 1;
      }
    }
    if (rename(tmp.c_str(), dir.c_str()) != 0) {  // another run got there first
      std::string cmd = "/bin/rm -rf '" + tmp + "'";
      if (std::system(cmd.c_str()) != 0) {}
      if (stat(exe.c_str(), &st) != 0) {
        fprintf(stderr, "inkspeed: cannot install the runtime into %s\n", dir.c_str());
        return 1;
      }
    }
  }
  close(fd);
  setenv("INKSPEED_LAUNCHER", self.c_str(), 1);
  execv(exe.c_str(), argv);
  perror(("inkspeed: cannot run " + exe).c_str());
  return 1;
}
