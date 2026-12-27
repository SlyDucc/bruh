// Report failures to the Python caller without unwinding through the C ABI.
#pragma once

#include <exception>
#include <stdexcept>
#include <string>

namespace bruh {

template <class Fn>
const char* checked(Fn fn) noexcept {
  try {
    fn();
    return nullptr;
  } catch (const std::exception& error) {
    static thread_local std::string message;
    message = error.what();
    return message.c_str();
  } catch (...) {
    return "unknown error in the Sim adapter";
  }
}

}  // namespace bruh
