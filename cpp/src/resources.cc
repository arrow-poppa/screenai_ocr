// SPDX-License-Identifier: MPL-2.0
#include "resources.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>

namespace screenai {

std::shared_ptr<Resources> Resources::FromDirectory(const std::string& root) {
  auto r = std::make_shared<Resources>();
  r->read_ = [root](const std::string& rel, std::string* out) {
    std::ifstream f(root + "/" + rel, std::ios::binary);
    if (!f) return false;
    out->assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return !out->empty();
  };
  return r;
}

std::shared_ptr<Resources> Resources::FromCallbacks(SizeFn size_fn, ContentFn content_fn) {
  auto r = std::make_shared<Resources>();
  r->read_ = [size_fn, content_fn](const std::string& rel, std::string* out) {
    const uint32_t n = size_fn(rel.c_str());
    if (n == 0) return false;
    out->assign(n, '\0');
    content_fn(rel.c_str(), n, out->data());
    return true;
  };
  return r;
}

bool Resources::Read(const std::string& relative_path, std::string* out) const {
  const bool ok = read_(relative_path, out);
  if (const char* v = std::getenv("SCREENAI_LOG_READS"); v && *v && std::strcmp(v, "0") != 0) {
    std::fprintf(stderr, "SCREENAI_READ\t%s\t%zu\t%d\n", relative_path.c_str(), ok ? out->size() : size_t{0},
                 ok ? 1 : 0);
  }
  return ok;
}

}  // namespace screenai
