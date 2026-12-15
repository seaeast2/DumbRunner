#pragma once
#include <stdexcept>

namespace dr {
struct BudgetExceeded : std::runtime_error { using std::runtime_error::runtime_error; };
struct DeviceOOM : BudgetExceeded { using BudgetExceeded::BudgetExceeded; };
}
