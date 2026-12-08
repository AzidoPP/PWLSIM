#pragma once
// Number and list formatting that reproduces Python's text forms, so that messages of the C++ core read
// exactly like those of the Python engine ('%g', '%.12g', '%.2e', str(float), repr(list of str)).

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <system_error>
#include <vector>

namespace pwlsim::pyfmt {

// '%.<prec>g' % v  (C printf and Python agree for finite values; Python spells inf / nan)
inline std::string g(double v, int prec = 6) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*g", prec, v);
    return buf;
}

// '%.<prec>e' % v
inline std::string e(double v, int prec) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*e", prec, v);
    return buf;
}

// str(v) / repr(v) of a Python float: shortest round-trip digits, positional for 1e-4 <= |v| < 1e16,
// otherwise d.ddde+XX; always a '.0' or an exponent so that it reads as a float
inline std::string repr(double v) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
    if (v == 0.0) return std::signbit(v) ? "-0.0" : "0.0";
    char buf[64];
    auto res = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::scientific);
    std::string s(buf, res.ptr);                 // e.g. "-1.2345e-07", shortest digits
    const auto epos = s.find('e');
    const int exp10 = std::atoi(s.c_str() + epos + 1);
    std::string mant = s.substr(0, epos);
    const bool neg = !mant.empty() && mant[0] == '-';
    if (neg) mant.erase(0, 1);
    std::string digits;
    for (char c : mant) if (c != '.') digits.push_back(c);
    std::string out = neg ? "-" : "";
    if (exp10 >= -4 && exp10 < 16) {
        // Python repr: positional when -4 <= exp10 < 16 (float_repr_style 'short', 'r' format)
        if (exp10 >= 0) {
            const size_t ip = static_cast<size_t>(exp10) + 1;
            if (digits.size() <= ip) {
                out += digits + std::string(ip - digits.size(), '0') + ".0";
            } else {
                out += digits.substr(0, ip) + "." + digits.substr(ip);
            }
        } else {
            out += "0." + std::string(static_cast<size_t>(-exp10 - 1), '0') + digits;
        }
        return out;
    }
    out += digits.substr(0, 1);
    if (digits.size() > 1) out += "." + digits.substr(1);
    char eb[16];
    std::snprintf(eb, sizeof(eb), "e%c%02d", exp10 < 0 ? '-' : '+', exp10 < 0 ? -exp10 : exp10);
    out += eb;
    return out;
}

// repr(list_of_str), names assumed free of quotes and backslashes (element names)
inline std::string str_list(const std::vector<std::string>& v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) out += ", ";
        out += "'" + v[i] + "'";
    }
    out += "]";
    return out;
}

}  // namespace pwlsim::pyfmt
