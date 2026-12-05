// Inkling 2 Mini as an engine.h Runner: the target, the DSpark drafter and their caches.
#pragma once
#include <memory>
#include <string>

#include "draft.h"
#include "engine.h"
#include "model.h"

namespace inkling {

class InklingRunner : public Runner {
 public:
  InklingRunner(const std::string& model_path, int depth);
  ~InklingRunner() override;
  void reset() override;
  int run(const std::vector<int>& feed, float temp, const std::function<bool(int)>& emit,
          RunStats& stats) override;

 private:
  int depth_;
  std::unique_ptr<Model> model_;
  std::unique_ptr<Drafter> drafter_;
  Cache cache_;
  DraftCache dcache_;
};

}  // namespace inkling
