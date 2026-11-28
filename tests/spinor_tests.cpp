#include <iostream>
#include <wvdw/complex.hpp>

namespace wvdw {

template <typename T>
std::ostream& operator<<(std::ostream& os, const complex<T>& a) {
    if (a.im>=0) {
        os << "(" << a.re << "+" << a.im << "i)";
    } else {
        os << "(" << a.re << "-" << -a.im << "i)";
    }
    return os;
}

} // namespace wvdw

int main() {
    double x(10.);
    wvdw::complex<double> z1{1.0, 1.0};
    wvdw::complex<double> z2{3.0, 5.0};
    std::cout << "x=" << x <<"\n";
    std::cout << "z1=" << z1 <<"\n";
    std::cout << "z2=" << z2 <<"\n";
    std::cout << "-z1=" << -z1 <<"\n";
    std::cout << "z1+z2=" << z1+z2 <<"\n";
    std::cout << "z1-z2=" << z1-z2 <<"\n";
    std::cout << "z1*z2=" << z1*z2 <<"\n";
    std::cout << "x*z1=" << x*z1 <<"\n";
    std::cout << "z1*x=" << z1*x <<"\n";
    std::cout << "z1/z2=" << z1/z2 <<"\n";
    std::cout << "z1/x=" << z1/x <<"\n";
    std::cout << "conj(z1)=" << conj(z1) <<"\n";
    std::cout << "|z1|^2=" << abs2(z1) <<"\n";
    std::cout << "|z1|=" << abs(z1) <<"\n";
    std::cout << "arg(z1)=" << arg(z1) <<"\n";
    std::cout << "arg(conj(-z1))=" << arg(conj(-z1)) <<"\n";
    std::cout << "arg(-z1)=" << arg(-z1) <<"\n";
    std::cout << "arg(conj(z1))=" << arg(conj(z1)) <<"\n";
    return 0;
}