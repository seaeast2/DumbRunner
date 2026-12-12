#pragma once
#include "tensor.h"

#include <functional>
#include <string>

namespace dr::tensor {

// Nodes are registered in dependency order. The last node is the result.
// Kernels borrow their inputs and output for the duration of a single call.
class Graph {
public:
    using Id = size_t;
    using Kernel = std::function<void(std::span<const View>, const View&)>;
    Id add(std::string name, Shape shape, std::vector<Id> inputs, Kernel kernel,
           DType dtype = DType::F32);
    struct Slot {
        uint64_t offset, bytes;
        Id last_consumer;
    };
    struct Layout {
        std::vector<Slot> slots;
        uint64_t workspace_bytes = 0;
    };
    Layout plan() const;
    View run(const std::function<void()>& check = {}, uint64_t limit = UINT64_MAX) const;
private:
    struct Node {
        std::string name;
        Shape shape;
        std::vector<Id> inputs;
        Kernel kernel;
        DType dtype;
    };
    std::vector<Node> nodes_;
};

} // namespace dr::tensor
