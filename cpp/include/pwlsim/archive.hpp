#pragma once
// A record as bytes: Writer and Reader pass through the same fields(archive, object) of a structure, one definition for both
// directions.  The bytes are those of the machine (binary64, little endian on every platform the core is built for).
#include "pwlsim/pair.hpp"
#include "pwlsim/types.hpp"

#include <concepts>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace pwlsim {


// writes to `out`, or only counts the bytes where that is null
class Writer {
public:
    explicit Writer(char* out) : out_(out) {}
    void bytes(const void* from, size_t count) {
        if (out_ && count) std::memcpy(out_ + size, from, count);
        size += count;
    }
    size_t size = 0;

private:
    char* out_;
};

class Reader {
public:
    Reader(const char* from, size_t count) : from_(from), left(count) {}
    void bytes(void* to, size_t count) {
        require(count);
        if (count) std::memcpy(to, from_, count);
        from_ += count;
        left -= count;
    }
    void require(size_t count) const {
        if (count > left) throw PwlException(PWL_ERR_INPUT, "the bytes of a record end before the record does");
    }

private:
    const char* from_;

public:
    size_t left;
};

template <class A, class T>
    requires std::is_arithmetic_v<T> || std::is_enum_v<T>
void field(A& a, T& value) {
    a.bytes(&value, sizeof(T));
}

// the length of a list; a reader checks it against what is left before anything is allocated
template <class A, class L>
void list_size(A& a, L& list, size_t element) {
    int64_t count = static_cast<int64_t>(list.size());
    field(a, count);
    if constexpr (std::same_as<A, Reader>) {
        if (count < 0 || static_cast<uint64_t>(count) > a.left / element) a.require(a.left + 1);
        list.resize(static_cast<size_t>(count));
    }
}

template <class A, class T>
void field(A& a, T& value);

template <class A>
void fields(A& a, std::string& text) {
    list_size(a, text, 1);
    a.bytes(text.data(), text.size());
}

template <class A, class T>
void fields(A& a, std::vector<T>& list) {
    if constexpr (std::is_arithmetic_v<T>) {
        list_size(a, list, sizeof(T));
        a.bytes(list.data(), list.size() * sizeof(T));
    } else {
        list_size(a, list, 1);
        for (T& item : list) field(a, item);
    }
}


template <class A, class T, class U>
void fields(A& a, std::pair<T, U>& both) {
    field(a, both.first);
    field(a, both.second);
}

template <class A, class T>
void field(A& a, T& value) {
    fields(a, value);
}

template <class A, class... T>
void io(A& a, T&... values) {
    (field(a, values), ...);
}

template <class A>
void fields(A& a, Matrix& m) {
    io(a, m.rows, m.cols, m.data);
}

template <class A>
void fields(A& a, PairState& z) {
    io(a, z.hi, z.lo);
}

template <class A>
void fields(A& a, ConfigKey& key) {
    io(a, key.vals);
}

} // namespace pwlsim
