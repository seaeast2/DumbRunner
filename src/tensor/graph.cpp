#include "graph.h"
#include <algorithm>
#include <map>
#include <stdexcept>
#include <utility>

namespace dr::tensor {
namespace {
constexpr uint64_t alignment = 64;

// Keep free ranges disjoint and merge neighbours when a value expires.
using Free = std::map<uint64_t, uint64_t>;
void release(Free& free, uint64_t offset, uint64_t bytes) {
    auto it = free.lower_bound(offset);
    if (it != free.end() && offset + bytes == it->first) {
        bytes += it->second;
        it = free.erase(it);
    }
    if (it != free.begin()) {
        auto left = std::prev(it);
        if (left->first + left->second == offset) {
            left->second += bytes;
            return;
        }
    }
    free.emplace_hint(it, offset, bytes);
}

uint64_t acquire(Free& free, uint64_t bytes, uint64_t& high_water) {
    for (auto it = free.begin(); it != free.end(); ++it) {
        if (it->second < bytes) continue;
        auto [offset, size] = *it;
        free.erase(it);
        if (size > bytes) free.emplace(offset + bytes, size - bytes);
        return offset;
    }
    if (bytes > UINT64_MAX - high_water) throw std::overflow_error("graph workspace overflow");
    high_water += bytes;
    return high_water - bytes;
}
} // namespace

Graph::Id Graph::add(std::string name, Shape shape, std::vector<Id> inputs, Kernel kernel, DType dtype) {
    if (name.empty() || !kernel || !storage_bytes(dtype, shape))
        throw std::invalid_argument("invalid graph operation");
    for (Id input : inputs)
        if (input >= nodes_.size()) throw std::invalid_argument("missing graph input for " + name);
    nodes_.push_back({std::move(name), std::move(shape), std::move(inputs), std::move(kernel), dtype});
    return nodes_.size() - 1;
}

Graph::Layout Graph::plan() const {
    if (nodes_.empty()) throw std::invalid_argument("empty graph");
    Layout layout;
    auto& slots = layout.slots;
    for (Id i = 0; i < nodes_.size(); ++i) {
        const auto& node = nodes_[i];
        const uint64_t n = storage_bytes(node.dtype, node.shape);
        if (n > UINT64_MAX - (alignment - 1)) throw std::overflow_error("graph alignment overflow");
        slots.push_back({0, (n + alignment - 1) & ~(alignment - 1), i});
        for (Id j : node.inputs) slots[j].last_consumer = i;
    }
    std::vector<std::vector<Id>> expired(nodes_.size());
    for (Id i = 0; i < nodes_.size(); ++i) expired[slots[i].last_consumer].push_back(i);
    Free free;
    for (Id i = 0; i < nodes_.size(); ++i) {
        slots[i].offset = acquire(free, slots[i].bytes, layout.workspace_bytes);
        // Inputs remain live through the entire kernel, including its output write.
        for (Id j : expired[i]) release(free, slots[j].offset, slots[j].bytes);
    }
    return layout;
}

View Graph::run(const std::function<void()>& check, uint64_t limit) const {
    const auto layout = plan();
    if (layout.workspace_bytes > limit) throw std::length_error("graph workspace exceeds budget");
    if (check) check();
    const auto buffer = Buffer::allocate(layout.workspace_bytes);
    auto at = [&](Id i) {
        return View(buffer, nodes_[i].dtype, nodes_[i].shape, layout.slots[i].offset);
    };
    std::vector<View> args;
    for (Id i = 0; i < nodes_.size(); ++i) {
        if (check) check();
        args.clear();
        for (Id input : nodes_[i].inputs) args.push_back(at(input));
        nodes_[i].kernel(args, at(i));
    }
    return at(nodes_.size() - 1);
}

} // namespace dr::tensor
