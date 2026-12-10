// proc/aa_ffbar.hpp
#pragma once

#include <cmath>
#include <wvdw/config.hpp>
#include <wvdw/index.hpp>
#include <wvdw/complex.hpp>
#include <wvdw/wavefunctions.hpp>

/****************************************************/
/* amplitude                                        */
/****************************************************/

// compute aa -> ffbar amplitude;
// arguments are weyl spinors
template <typename T, wvdw::polindex P1, wvdw::polindex P2, wvdw::polindex P3, wvdw::polindex P4>
WVDW_HD wvdw::complex<T> amp(wvdw::spinor<T, wvdw::index::l> k1, wvdw::spinor<T, wvdw::index::l> k2,
                             wvdw::eigenkappas<T> kaps, wvdw::eigenkappas<T> kapsp,
                             T pk1, T pk2, T mf, T Qf, T e) {

    static_assert(P1 != wvdw::polindex::l && P2 != wvdw::polindex::l &&
                  P3 != wvdw::polindex::l && P4 != wvdw::polindex::l,
                  "photon and fermion helicities must be + or -");

    auto pref = Qf*Qf*e*e/T(2)/pk1/pk2;

    /***** fermion-helicity dependent assignment of phi/psi to kap1/kap2 *****/

    wvdw::spinor<T, wvdw::index::l> phi, psi;
    // sig=+
    if constexpr (P3 == wvdw::polindex::p) {
        phi =  kaps.kap1;
        psi = -kaps.kap2;
    }
    // sig=-
    else if constexpr (P3 == wvdw::polindex::m) {
        phi =  kaps.kap2;
        psi =  kaps.kap1;
    }

    wvdw::spinor<T, wvdw::index::l> phip, psip;
    // sigp=+
    if constexpr (P4 == wvdw::polindex::p) {
        phip = -kapsp.kap2;
        psip =  kapsp.kap1;
    }
    // sigp=-
    else if constexpr (P4 == wvdw::polindex::m) {
        phip =  kapsp.kap1;
        psip =  kapsp.kap2;
    }

    /***** photon-helicity dependent amplitude formulas *****/

    // lbd1=+, lbd2=+
    if constexpr (P1 == wvdw::polindex::p && P2 == wvdw::polindex::p) {
        auto k1k2 = k1*k2;
        return pref*mf*k1k2*k1k2*conj(phi*psip);
    }
    // lbd1=-, lbd2=-
    else if constexpr (P1 == wvdw::polindex::m && P2 == wvdw::polindex::m) {
        auto k1k2 = k1*k2;
        return pref*mf*conj(k1k2*k1k2)*(phip*psi);
    }
    // lbd1=+, lbd2=-
    else if constexpr (P1 == wvdw::polindex::p && P2 == wvdw::polindex::m) {
        auto k2Pk1 = conj(k2*kaps.kap1)*(k1*kaps.kap1) + conj(k2*kaps.kap2)*(k1*kaps.kap2);
        return -pref*k2Pk1*((k1*phip)*conj(k2*phi) + (k1*psi)*conj(k2*psip));
    }
    // lbd1=-, lbd2=+
    else if constexpr (P1 == wvdw::polindex::m && P2 == wvdw::polindex::p) {
        auto k1Pk2 = conj(k1*kaps.kap1)*(k2*kaps.kap1) + conj(k1*kaps.kap2)*(k2*kaps.kap2);
        return -pref*k1Pk2*((k2*phip)*conj(k1*phi) + (k2*psi)*conj(k1*psip));
    }
}

// compute aa -> ffbar amplitude, wrapper;
// arguments are momenta
template <typename T, wvdw::polindex P1, wvdw::polindex P2, wvdw::polindex P3, wvdw::polindex P4>
WVDW_HD wvdw::complex<T> amp(wvdw::momentum<T> k1mu, wvdw::momentum<T> k2mu,
                             wvdw::momentum<T> pmu, wvdw::momentum<T> ppmu,
                             T mf, T Qf, T e) {
    T pk1 = pmu*k1mu;
    T pk2 = pmu*k2mu;
    auto k1    = vec2eigenkap(k1mu, T(0)).kap1;
    auto k2    = vec2eigenkap(k2mu, T(0)).kap1;
    auto kaps  = vec2eigenkap(pmu, mf);
    auto kapsp = vec2eigenkap(ppmu, mf);
    return amp<T, P1, P2, P3, P4>(k1, k2, kaps, kapsp, pk1, pk2, mf, Qf, e);
}

/****************************************************/
/* squared ME2, open polarizations                  */
/****************************************************/

// compute aa -> ffbar ME2 with open polarizations;
// arguments are weyl spinors
template <typename T, wvdw::polindex P1, wvdw::polindex P2, wvdw::polindex P3, wvdw::polindex P4>
WVDW_HD T me2(wvdw::spinor<T, wvdw::index::l> k1, wvdw::spinor<T, wvdw::index::l> k2,
              wvdw::eigenkappas<T> kaps, wvdw::eigenkappas<T> kapsp,
              T pk1, T pk2, T mf, T Qf, T e) {
    return abs2(amp<T, P1, P2, P3, P4>(k1, k2, kaps, kapsp, pk1, pk2, mf, Qf, e));
}

/****************************************************/
/* squared ME2, IS polarizations averaged           */
/****************************************************/

// compute aa -> ffbar ME2 with IS polarizations averaged;
// arguments are weyl spinors
template <typename T, wvdw::polindex P3, wvdw::polindex P4>
WVDW_HD T me2_ss_is(wvdw::spinor<T, wvdw::index::l> k1, wvdw::spinor<T, wvdw::index::l> k2,
                    wvdw::eigenkappas<T> kaps, wvdw::eigenkappas<T> kapsp,
                    T pk1, T pk2, T mf, T Qf, T e) {

    T res = me2<T, wvdw::polindex::p, wvdw::polindex::p, P3, P4>(k1, k2, kaps, kapsp, pk1, pk2, mf, Qf, e)
          + me2<T, wvdw::polindex::p, wvdw::polindex::m, P3, P4>(k1, k2, kaps, kapsp, pk1, pk2, mf, Qf, e)
          + me2<T, wvdw::polindex::m, wvdw::polindex::p, P3, P4>(k1, k2, kaps, kapsp, pk1, pk2, mf, Qf, e)
          + me2<T, wvdw::polindex::m, wvdw::polindex::m, P3, P4>(k1, k2, kaps, kapsp, pk1, pk2, mf, Qf, e);

    return res/T(4);
}

/****************************************************/
/* squared ME2, IS/FS polarizations averaged/summed */
/****************************************************/

// compute aa -> ffbar ME2 with IS/FS polarizations averaged/summed;
// arguments are weyl spinors
template <typename T>
WVDW_HD T me2_ss(wvdw::spinor<T, wvdw::index::l> k1, wvdw::spinor<T, wvdw::index::l> k2,
                 wvdw::eigenkappas<T> kaps, wvdw::eigenkappas<T> kapsp,
                 T pk1, T pk2, T mf, T Qf, T e) {
    return me2_ss_is<T, wvdw::polindex::p, wvdw::polindex::p>(k1, k2, kaps, kapsp, pk1, pk2, mf, Qf, e)
         + me2_ss_is<T, wvdw::polindex::p, wvdw::polindex::m>(k1, k2, kaps, kapsp, pk1, pk2, mf, Qf, e)
         + me2_ss_is<T, wvdw::polindex::m, wvdw::polindex::p>(k1, k2, kaps, kapsp, pk1, pk2, mf, Qf, e)
         + me2_ss_is<T, wvdw::polindex::m, wvdw::polindex::m>(k1, k2, kaps, kapsp, pk1, pk2, mf, Qf, e);
}

// compute aa -> ffbar ME2 with IS/FS polarizations averaged/summed, wrapper;
// arguments are momenta
template <typename T>
WVDW_HD T me2_ss(wvdw::momentum<T> k1mu, wvdw::momentum<T> k2mu,
                 wvdw::momentum<T> pmu, wvdw::momentum<T> ppmu,
                 T mf, T Qf, T e) {
    T pk1 = pmu*k1mu;
    T pk2 = pmu*k2mu;
    auto k1    = vec2eigenkap(k1mu, T(0)).kap1;
    auto k2    = vec2eigenkap(k2mu, T(0)).kap1;
    auto kaps  = vec2eigenkap(pmu, mf);
    auto kapsp = vec2eigenkap(ppmu, mf);
    return me2_ss<T>(k1, k2, kaps, kapsp, pk1, pk2, mf, Qf, e);
}

// compute aa -> ffbar ME2 with IS/FS polarizations averaged/summed, wrapper;
// struct that holds parameters mf, Qf, e and a function whose arguments are
// only the momenta, so it can be used as monte carlo integrand
template <typename T>
struct me2_ss_integrand {
    T mf, Qf, e;
    WVDW_HD T operator()(wvdw::momentum<T> k1mu, wvdw::momentum<T> k2mu,
                       wvdw::momentum<T> pmu, wvdw::momentum<T> ppmu) const {
        return me2_ss(k1mu, k2mu, pmu, ppmu, mf, Qf, e);
    }
};

/****************************************************/
/* Breit-Wheeler reference for total XS             */
/****************************************************/

// see doi: 10.1103/PhysRev.155.1404
template <typename T>
WVDW_HD T breit_wheeler_totxs(T sqrts, T mf, T Qf, T alpha) {
    using std::sqrt;
    using std::log;
    T beta  = sqrt(T(1) - T(4)*mf*mf/sqrts/sqrts);
    T beta2 = beta*beta;
    return Qf*Qf*(T(M_PI)*alpha*alpha/mf/mf/T(2))*(T(1) - beta2)*(
        (T(3) - beta2*beta2)*log((T(1) + beta)/(T(1) - beta))
        - T(2)*beta*(T(2) - beta2)
    );
}