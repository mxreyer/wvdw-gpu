// include/wvdw/index.hpp
#pragma once

#include <wvdw/config.hpp>

namespace wvdw{

// index type: lower, upper, lower-dotted, upper-dotted
enum class index { l, u, ld, ud };

// check if upper index
WVDW_HD constexpr bool is_upper(index ind) {
    if (ind == index::u || ind == index::ud) return true;
    return false;
}

// check if lower index
WVDW_HD constexpr bool is_lower(index ind) {
    if (ind == index::l || ind == index::ld) return true;
    return false;
}

// check if dotted index
WVDW_HD constexpr bool is_dotted(index ind) {
    if (ind == index::ld || ind == index::ud) return true;
    return false;
}

// check if dotting of two indices matches
WVDW_HD constexpr bool is_dotsmatch(index ind1, index ind2) {
    if (is_dotted(ind1) && is_dotted(ind2)) return true;
    else if (!is_dotted(ind1) && !is_dotted(ind2)) return true;
    return false;
}

// check if indices can be contracted
WVDW_HD constexpr bool is_contractable(index ind1, index ind2) {
    if (is_dotsmatch(ind1,ind2)) {
        if ((is_upper(ind1) && is_lower(ind2)) || (is_upper(ind2) && is_lower(ind1))) {
            return true;
        }
    }
    return false;
}

// dotted <-> undotted index
WVDW_HD constexpr index dot_ind(index ind) {
    switch (ind) {
        case index::l:
            return index::ld;
        case index::u:
            return index::ud;
        case index::ld:
            return index::l;   
        case index::ud:
            return index::u;
    }
}

// raise index (does nothing on index that is already upper)
WVDW_HD constexpr index raise_ind(index ind) {
    switch (ind) {
        case index::l:
            return index::u;
        case index::u:
            return index::u;
        case index::ld:
            return index::ud;   
        case index::ud:
            return index::ud;
    }
}

// lower index (does nothing on index that is already lower)
WVDW_HD constexpr index lower_ind(index ind) {
    switch (ind) {
        case index::l:
            return index::l;
        case index::u:
            return index::l;
        case index::ld:
            return index::ld;   
        case index::ud:
            return index::ld;
    }
}

} // namespace wvdw